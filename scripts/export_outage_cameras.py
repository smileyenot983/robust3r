#!/usr/bin/env python3
"""Recover predicted cameras by replaying and verifying one saved outage run."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

import outage_candidates as candidate


def main():
    import torch
    from torch.utils.data._utils.collate import default_collate
    from eval.benchmark.adapters import create_adapter
    from eval.benchmark.dataset_registry import build_datasets

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.run_dir/'run.json').read_text())
    parameters = meta['parameters']
    checkpoint = Path(meta['checkpoint'])
    if candidate.digest(checkpoint) != meta['checkpoint_sha256']:
        raise ValueError('Checkpoint differs from the saved run')
    torch.set_num_threads(4)
    torch.manual_seed(parameters['seed'])
    np.random.seed(parameters['seed'])
    dataset = build_datasets({'datasets': {meta['dataset']: meta['dataset_config']}}, [meta['dataset']], {},
                             size=parameters['size'], num_views=meta['sample_from'], seq_length=parameters['frames'])[meta['dataset']]
    dataset._rng = np.random.default_rng(parameters['seed'])
    if candidate.scene_name(dataset, meta['dataset_index']) != meta['scene']:
        raise ValueError('Dataset scene enumeration changed')
    batch = list(default_collate([dataset[meta['dataset_index']]]))
    adapter = create_adapter('Blind3r', str(checkpoint), 'cuda', model_update_type=parameters['model_update_type'],
                             fast_inference=True, fully_recurrent=True, revisit=1)
    from dust3r.utils.camera import pose_encoding_to_camera
    poses = []

    class CaptureCameras:
        def model_settings(self):
            return adapter.model_settings()

        def predict(self, views):
            result = adapter.predict(views)
            for prediction in result.predictions:
                pose = prediction['camera_pose']
                if pose.shape[-2:] != (4, 4):
                    pose = pose_encoding_to_camera(pose)
                poses.append(pose.detach().float().cpu().numpy()[0])
            return result

    replay_args = SimpleNamespace(**parameters, device='cuda')
    with tempfile.TemporaryDirectory(prefix='outage-camera-replay-') as temporary:
        replay = Path(temporary)
        candidate.export_scene(CaptureCameras(), batch, replay, replay_args, {})
        replay_meta = json.loads((replay/'run.json').read_text())
        max_error = 0.
        for i, frame in enumerate(meta['frames']):
            if frame != replay_meta['frames'][i]:
                raise ValueError(f'Selected source frame or exported point count changed at view {i+1}')
            filename = f'cloud-{i:04d}.npz'
            with np.load(args.run_dir/filename) as saved, np.load(replay/filename) as fresh:
                np.testing.assert_array_equal(saved['colors'], fresh['colors'])
                np.testing.assert_allclose(saved['positions'], fresh['positions'], rtol=0, atol=1e-5)
                max_error = max(max_error, float(np.max(np.abs(saved['positions']-fresh['positions']), initial=0)))
    poses = np.stack(poses)
    if poses.shape != (len(meta['frames']), 4, 4) or not np.isfinite(poses).all():
        raise ValueError('Invalid predicted camera poses')
    output = {'scene': meta['scene'], 'coordinate_system': 'Predicted camera-to-world, OpenCV camera axes.',
              'source': 'Same-checkpoint replay, verified against every saved per-view point cloud and source frame; no alignment.',
              'run_json_sha256': candidate.digest(args.run_dir/'run.json'), 'checkpoint_sha256': meta['checkpoint_sha256'],
              'max_replay_position_error': max_error, 'frames': [
                  {'view': frame['view'], 'source': frame['source'], 'rgb_available': frame['rgb_available'],
                   'camera_to_world': pose.tolist()} for frame, pose in zip(meta['frames'], poses)]}
    args.output.write_text(json.dumps(output, indent=2)+'\n')
    print(f'Exported {len(poses)} predicted cameras; maximum replay position difference: {max_error:.8g}', flush=True)


if __name__ == '__main__':
    main()
