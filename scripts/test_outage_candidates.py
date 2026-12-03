"""Synthetic checks only: no checkpoint loading or method inference."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import outage_candidates as candidate


def views():
    return [{'img': torch.ones(1, 3, 12, 16), 'depthmap': torch.ones(1, 12, 16) * 2,
             'camera_pose': torch.eye(4)[None], 'camera_intrinsics': torch.eye(3)[None],
             'valid_mask': torch.ones(1, 12, 16, dtype=torch.bool),
             'instance': [f'frame-{i}'], 'label': ['synthetic']}
            for i in range(4)]


class FakeAdapter:
    def predict(self, batch):
        # Verify the actual model interface rather than only testing the CLI interval.
        assert [bool(v['img_mask'][0]) for v in batch] == [True, False, False, True]
        for i, view in enumerate(batch):
            assert bool(view['depth_present'][0])
            assert not bool(view['pose_present'][0])
            assert not bool(view['intrinsics_present'][0])
            if i in (1, 2):
                assert torch.count_nonzero(view['img']) == 0
        predictions = []
        height, width = batch[0]['img'].shape[-2:]
        y, x = torch.meshgrid(torch.linspace(-.5, .5, height), torch.linspace(-.5, .5, width), indexing='ij')
        for i in range(len(batch)):
            points = torch.stack((x + i * .3, y, x * 0 + 2), -1)[None]
            predictions.append({'pts3d_in_other_view': points, 'conf': torch.ones(1, height, width) * 5})
        return SimpleNamespace(predictions=predictions)

    def model_settings(self):
        return {'synthetic': True, 'fully_recurrent': True, 'revisit': 1}


def options(root):
    return argparse.Namespace(command='run', config=root / 'config.yaml', datasets='all',
                              output=root / 'results', scene='*', limit=None, frames=4,
                              cutoff=[], outage=[.25, .75], checkpoint=root / 'fake-checkpoint',
                              model_update_type='cut3r', device='cpu', precision='fp32', size=224,
                              seed=0, confidence=2.5, stride=2, voxel=.008,
                              render_points=1000, no_video=True)


class OutageCandidatesTest(unittest.TestCase):
    def test_prefers_system_x264_when_conda_only_has_openh264(self):
        conda = '/conda/bin/ffmpeg'
        responses = [SimpleNamespace(returncode=0, stdout=' V..... libopenh264 OpenH264\n', stderr=''),
                     SimpleNamespace(returncode=0, stdout=' V..... libx264 H264\n', stderr=''),
                     SimpleNamespace(returncode=0, stderr=b'')]
        with patch.object(candidate.shutil, 'which', return_value=conda), \
             patch.object(candidate.subprocess, 'run', side_effect=responses):
            binary, flags = candidate.video_encoder()
        self.assertEqual(binary, '/usr/bin/ffmpeg')
        self.assertIn('libx264', flags)

    def test_openh264_fallback_omits_x264_specific_flags(self):
        response = SimpleNamespace(returncode=0, stdout=' V..... libopenh264 OpenH264\n', stderr='')
        with patch.object(candidate.subprocess, 'run', side_effect=[response, SimpleNamespace(returncode=0, stderr=b'')]):
            binary, flags = candidate.video_encoder('/conda/bin/ffmpeg')
        self.assertEqual(binary, '/conda/bin/ffmpeg')
        self.assertIn('libopenh264', flags)
        self.assertNotIn('-preset', flags)
        self.assertNotIn('-crf', flags)

    def test_rejects_listed_encoder_with_broken_runtime_library(self):
        responses = [SimpleNamespace(returncode=0, stdout=' V..... libopenh264 OpenH264\n', stderr=''),
                     SimpleNamespace(returncode=1, stderr=b'Incorrect library version loaded')]
        with patch.object(candidate.subprocess, 'run', side_effect=responses):
            with self.assertRaisesRegex(RuntimeError, 'Incorrect library version loaded'):
                candidate.video_encoder('/conda/bin/ffmpeg')

    def test_reports_encoder_error_instead_of_broken_pipe(self):
        command = [sys.executable, '-c',
                   'import sys; sys.stderr.write("Unrecognized option preset\\n"); sys.exit(2)']
        with self.assertRaisesRegex(RuntimeError, 'Video encoding failed.*Unrecognized option preset'):
            candidate.encode_video(command, [b'0' * (2 * 1024 * 1024)])

    def test_default_sampling_spans_full_sequence_through_real_loader(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = options(root)
            scene = root / 'data' / 'room'
            scene.mkdir(parents=True)
            for frame_id in (1, 3, 4, 9, 15, 30, 99):
                stem = scene / f'frame-{frame_id:06d}'
                Image.fromarray(np.full((48, 64, 3), 255, dtype=np.uint8)).save(str(stem) + '.color.png')
                Image.fromarray(np.full((48, 64), 2000, dtype=np.uint16)).save(str(stem) + '.depth.png')
                np.savetxt(str(stem) + '.pose.txt', np.eye(4))
            args.config.write_text(f'''datasets:
  synthetic:
    target: eval.benchmark.data.FlatRGBDPose
    root: {root / 'data'}
    kwargs:
      dataset_name: fixture
      intrinsics: [58, 58, 31, 23]
      seed: 42
''')
            args.checkpoint.write_text('not a model')
            with patch('eval.benchmark.adapters.create_adapter', return_value=FakeAdapter()):
                self.assertEqual(candidate.batch_run(args), 0)
            meta = json.loads(next(args.output.glob('*/*/run.json')).read_text())
            self.assertIsNone(meta['sample_from'])
            self.assertEqual([frame['label'] for frame in meta['frames']],
                             ['room/frame-000001', 'room/frame-000004', 'room/frame-000015', 'room/frame-000099'])

    def test_outage_and_export_do_not_reveal_withheld_rgb(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = options(root)
            folder = args.output / 'synthetic' / 'scene'
            folder.mkdir(parents=True)
            candidate.export_scene(FakeAdapter(), views(), folder, args,
                                   {'dataset': 'synthetic', 'scene': '<room>'})
            meta = json.loads((folder / 'run.json').read_text())
            self.assertEqual(meta['outage'], [1, 3])
            with np.load(folder / 'cloud-0001.npz') as cloud:
                self.assertFalse(bool(cloud['rgb_available']))
                self.assertTrue(np.all(cloud['colors'] < 255))
                self.assertEqual(len(cloud['positions']), 48)
            candidate.render_scene(folder, args)
            candidate.gallery(args.output)
            document = (args.output / 'index.html').read_text()
            self.assertIn('&lt;room&gt;', document)
            self.assertNotIn('<room>', document)
            self.assertTrue((folder / 'view-2.jpg').exists())
            with np.load(folder / 'final.npz') as cloud:
                # Display filtering retains actual predictions, without moving them.
                np.testing.assert_array_equal(cloud['positions'][:, 2], 2)
                self.assertGreater(len(cloud['positions']), 48)
            self.assertIn(b'format binary_little_endian', (folder / 'final.ply').read_bytes()[:100])
            if shutil.which('ffmpeg'):
                args.no_video = False
                candidate.render_scene(folder, args)
                duration = subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries',
                                                    'format=duration', '-of', 'csv=p=0',
                                                    str(folder / 'preview.mp4')], text=True)
                self.assertAlmostEqual(float(duration), (4 * 2 + 72) / 12, places=2)
                self.assertTrue(candidate.saved_video(folder))

    def test_resumes_without_inference_and_rejects_changed_settings(self):
        class Dataset:
            scene_list = ['room']
            def __len__(self):
                return 1
            def __getitem__(self, index):
                return [{key: value[0] for key, value in view.items()} for view in views()]

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = options(root)
            args.config.write_text('datasets:\n  synthetic:\n    target: fake.Dataset\n    root: /unused\n    sample_from: 4\n')
            args.checkpoint.write_text('not a model')
            with patch('eval.benchmark.dataset_registry.build_datasets', return_value={'synthetic': Dataset()}), \
                 patch('eval.benchmark.adapters.create_adapter', return_value=FakeAdapter()) as create:
                self.assertEqual(candidate.batch_run(args), 0)
                # Existing runs included a renderer-dependent script hash in their fingerprint.
                manifest = next(args.output.glob('*/*/run.json'))
                saved = json.loads(manifest.read_text())
                saved['script_sha256'] = 'previous script'
                saved['fingerprint'] = 'legacy fingerprint'
                manifest.write_text(json.dumps(saved))
                self.assertEqual(candidate.batch_run(args), 0)
                self.assertEqual(create.call_count, 1)
                args.confidence = 3
                self.assertEqual(candidate.batch_run(args), 1)
                self.assertEqual(create.call_count, 1)
                error = next(args.output.glob('*/*/error.json'))
                self.assertIn('Settings differ', error.read_text())

    def test_fusion_prefers_received_rgb_without_moving_points(self):
        clouds = [{'positions': np.array([[0., 0., 2.]]), 'colors': np.array([[90, 90, 90]], dtype=np.uint8),
                   'confidence': np.array([10.]), 'rgb_available': False},
                  {'positions': np.array([[.001, 0., 2.]]), 'colors': np.array([[255, 0, 0]], dtype=np.uint8),
                   'confidence': np.array([3.]), 'rgb_available': True}]
        points, colors = candidate.select_cloud(clouds, .01)
        np.testing.assert_array_equal(points, [[.001, 0., 2.]])
        np.testing.assert_array_equal(colors, [[255, 0, 0]])
        points, _ = candidate.select_cloud(clouds, 0)
        self.assertEqual(len(points), 2)
        clouds[0]['positions'] = np.empty((0, 3))
        clouds[0]['colors'] = np.empty((0, 3), dtype=np.uint8)
        clouds[0]['confidence'] = np.empty(0)
        points, _ = candidate.select_cloud(clouds[:1], .01)
        self.assertEqual(len(points), 0)

    def test_render_batch_continues_after_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ('a', 'b'):
                folder = root / 'synthetic' / name
                folder.mkdir(parents=True)
                (folder / 'run.json').write_text('{}')
            with patch('sys.argv', ['outage_candidates.py', 'render', '--output', str(root)]), \
                 patch.object(candidate, 'render_scene', side_effect=[ValueError('bad cloud'), None]) as render, \
                 patch.object(candidate, 'gallery'):
                self.assertEqual(candidate.main(), 1)
                self.assertEqual(render.call_count, 2)

    def test_outage_requires_warmup_and_recovery(self):
        self.assertEqual(candidate.outage_bounds(40, [.25, .75]), (10, 30))
        with self.assertRaises(ValueError):
            candidate.outage_bounds(4, [0, 1])


if __name__ == '__main__':
    unittest.main()
