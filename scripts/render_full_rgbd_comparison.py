#!/usr/bin/env python3
"""Render noisy-prior and RGB-outage comparisons with one shared style."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from eval.benchmark.align_ply_to_blind3r import read_ascii_ply, align_point_sets, transform_points, report_to_json
from outage_candidates import digest, video_encoder, encode_video
from render_teaser import render

METHODS = [('01_Robust3R', 'Blind3r_eval_interleaved_revisit2'),
           ('02_Pow3R', 'Pow3R_eval_interleaved'),
           ('03_MapAnything', 'MapAnything_eval_interleaved')]
WIDTH, HEIGHT = 960, 1200
RENDER_WIDTH, RENDER_HEIGHT = 1280, 1600
POINT_CAP = 500000
SCENES = {2: ('scene0709_00', -35, 24), 10: ('scene0717_00', -25, 24),
          3: ('scene0710_00', 25, 26), 11: ('scene0718_00', -25, 24),
          7: ('scene0714_00', -30, 24), 12: ('scene0719_00', -25, 24)}
OUTAGE_SAMPLES = [2, 10]
NOISY_CASES = {3: ('baddepth', 'depth'), 11: ('baddepth2', 'depth'),
               7: ('badpose', 'camera'), 12: ('badpose2', 'camera')}


def side_view_cameras(reference, yaw_center=0, elevation_degrees=22):
    low, high = np.quantile(reference, [.01, .99], axis=0)
    target = (low+high)/2
    core = reference[np.all((reference >= low) & (reference <= high), axis=1)]
    core = core[::max(1, len(core)//20000)]
    # Level the display camera from the room's dominant horizontal plane. The
    # point clouds themselves retain their previously computed transforms.
    sample = reference[::max(1, len(reference)//12000)]
    rng = np.random.default_rng(0)
    support, inliers = -1, None
    for _ in range(500):
        triangle = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
        length = np.linalg.norm(normal)
        if length < 1e-8:
            continue
        normal /= length
        if abs(normal[1]) < .75:
            continue
        valid = np.abs(((sample-triangle[0])*normal).sum(axis=1)) < .025
        if valid.sum() > support:
            support, inliers = int(valid.sum()), valid
    if inliers is None:
        raise ValueError('Could not estimate a level room orientation')
    _, _, vectors = np.linalg.svd(sample[inliers]-sample[inliers].mean(axis=0), full_matrices=False)
    up = vectors[-1]
    if up[1] > 0:
        up = -up
    horizontal = -target-up*np.dot(-target, up)
    horizontal /= np.linalg.norm(horizontal)
    axis = -up
    yaws = yaw_center+12*np.sin(np.linspace(0, 2*np.pi, 96, endpoint=False))
    bases = []
    elevation = np.deg2rad(elevation_degrees)
    for yaw in yaws:
        angle = np.deg2rad(yaw)
        side = horizontal*np.cos(angle)+np.cross(axis, horizontal)*np.sin(angle)
        side += axis*np.dot(axis, horizontal)*(1-np.cos(angle))
        forward = -(side*np.cos(elevation)+up*np.sin(elevation))
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        camera_up = np.cross(right, forward)
        bases.append(np.stack([right, -camera_up, forward], axis=1))
    focal = WIDTH/(2*np.tan(np.deg2rad(64)/2))
    distance = .2
    for basis in bases:
        q = (core-target) @ basis
        distance = max(distance, np.max(np.abs(q[:, 0])*focal/(WIDTH*.46)-q[:, 2]),
                       np.max(np.abs(q[:, 1])*focal/(HEIGHT*.44)-q[:, 2]), .11-np.min(q[:, 2]))
    cameras = [(target-basis[:, 2]*distance, basis, None, None) for basis in bases]
    return cameras, {'target': target.tolist(), 'up': up.tolist(), 'distance': float(distance),
                     'yaw_range_degrees': [yaw_center-12, yaw_center+12], 'elevation_degrees': elevation_degrees,
                     'framing': 'Central 1st–99th percentile room bounds fit throughout the camera sweep.'}


def presentation_colors(points, colors, camera):
    """Apply the same gentle exposure and surface lighting to every method."""
    tree = cKDTree(points)
    key = camera[1] @ np.array([-.35, -.65, -.68])
    key /= np.linalg.norm(key)
    shaded = np.empty_like(colors)
    for first in range(0, len(points), 8192):
        batch = points[first:first+8192]
        _, neighbors = tree.query(batch, k=min(12, len(points)), workers=1)
        local = points[neighbors]
        local = local-local.mean(axis=1, keepdims=True)
        covariance = np.einsum('nki,nkj->nij', local, local)
        _, vectors = np.linalg.eigh(covariance)
        light = .88+.12*np.abs(vectors[:, :, 0] @ key)
        exposed = (colors[first:first+len(batch)].astype(float)/255)**.86
        shaded[first:first+len(batch)] = np.rint(exposed*light[:, None]*255).clip(0, 255).astype('uint8')
    return shaded


def presentation_image(points, colors, camera):
    image = render(points, colors, camera, RENDER_WIDTH, RENDER_HEIGHT,
                   point_radius=3, background=(232, 236, 241))
    return image.resize((WIDTH, HEIGHT), Image.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, default=Path('/mnt/data/r.khafizov/robust3r_results'))
    parser.add_argument('--ffmpeg', default='/usr/bin/ffmpeg')
    parser.add_argument('--group', choices=['outage', 'noisy'], default='outage')
    parser.add_argument('--samples', type=int, nargs='+', choices=SCENES)
    parser.add_argument('--conditions', nargs='+', help='Render only these conditions, retaining the shared scene camera.')
    parser.add_argument('--preview-only', action='store_true')
    args = parser.parse_args()
    samples = args.samples or (OUTAGE_SAMPLES if args.group == 'outage' else list(NOISY_CASES))
    if any(sample not in (OUTAGE_SAMPLES if args.group == 'outage' else NOISY_CASES) for sample in samples):
        parser.error('Samples must belong to the selected comparison group.')
    if not args.preview_only:
        binary, codec = video_encoder(args.ffmpeg)
        codec = ['-c:v', 'libx264', '-preset', 'fast', '-crf', '18'] if 'libx264' in codec else codec
    for sample in samples:
        scene, yaw, elevation = SCENES[sample]
        if args.group == 'noisy':
            folder, kind = NOISY_CASES[sample]
            prefix = 'rgb_corrupt_depth' if kind == 'depth' else 'rgb_corrupt_poseintr'
            condition_labels = {prefix+'_strong': 'Strong prior corruption',
                                prefix+'_medium': 'Medium prior corruption', 'rgb_only': 'RGB only'}
            reference_condition = 'rgb_only'
        else:
            folder = 'norgb/'+scene
            condition_labels = {'midskip': 'Middle 50% of RGB missing', 'rgb_depth': 'Full RGB-D'}
            reference_condition = 'rgb_depth'
        media_root = ROOT/'robust3r_renders'/folder
        poster_root = ROOT/'static/images/frames/robust3r_renders'/folder
        reference_path = args.results_root/METHODS[0][1]/f'ply_clouds/scannet/{reference_condition}/sample{sample}_0.ply'
        # Robust3R retains the scene/frame manifest; the other archives retain
        # indexed ScanNet logs and run configuration instead.
        manifest_path = args.results_root/METHODS[0][1]/'manifest.jsonl'
        records = [json.loads(line) for line in manifest_path.read_text().splitlines()]
        identity = [r for r in records if r['dataset'] == 'scannet' and r['data_idx'] == sample]
        if len(identity) != 1 or any(label.split('/')[0] != scene for label in identity[0]['frame_labels']):
            raise ValueError(f'Source identity mismatch: {manifest_path}, sample {sample}, {scene}')
        identities = {}
        descriptions = []
        for stem, model in METHODS:
            description_path = args.results_root/model/'run_description.json'
            description = json.loads(description_path.read_text())
            dataset = description['datasets']['scannet']
            descriptions.append((dataset['target'], dataset['kwargs'], description['num_views'], description['seq_length']))
            log_paths = sorted((args.results_root/model/'scannet').glob('logs_[0-9]*.txt'))
            logs = '\n'.join(path.read_text() for path in log_paths)
            for scenario in condition_labels:
                if f'Idx: {sample}, Scenario: {scenario},' not in logs:
                    raise ValueError(f'Missing archived sample/scenario: {model}, {sample}, {scenario}')
            identities[stem] = {'scene_index_manifest': str(manifest_path), 'manifest_sha256': digest(manifest_path),
                                'record': identity[0], 'run_description': str(description_path),
                                'run_description_sha256': digest(description_path),
                                'indexed_logs': {str(path): digest(path) for path in log_paths},
                                'basis': 'Scene index from Robust3R manifest; matching ScanNet dataset settings and indexed scenario logs in each archive.'}
        if any(value != descriptions[0] for value in descriptions):
            raise ValueError('Archives must use identical dataset and frame selection settings')
        reference_hash = digest(reference_path)
        reference = read_ascii_ply(reference_path).points
        conditions = {}
        if args.conditions and not set(args.conditions).issubset(condition_labels):
            parser.error('Conditions must belong to the selected comparison group.')
        for condition in condition_labels:
            output = media_root/condition
            previous_path = output/'provenance.json'
            previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
            previous_methods = previous.get('methods', {}) if previous.get('reference_sha256') == reference_hash and previous.get('scene') == scene and previous.get('sample') == f'sample{sample}_0' else {}
            archive_path = output/'alignment_transforms.json'
            archive = json.loads(archive_path.read_text()) if archive_path.exists() else {}
            clouds, methods = [], {}
            for stem, model in METHODS:
                path = args.results_root/model/f'ply_clouds/scannet/{condition}/sample{sample}_0.ply'
                cloud = read_ascii_ply(path)
                source_hash = digest(path)
                cached = previous_methods.get(stem, {})
                if cached.get('sha256') == source_hash:
                    transform = np.array(cached['display_transform'])
                    report = cached['registration']
                elif condition == reference_condition and stem == METHODS[0][0]:
                    transform, report = np.eye(4), None
                elif (archive.get('anchor', {}).get('sha256') == reference_hash
                      and archive.get(stem[3:], {}).get('sha256') == source_hash):
                    anchor = np.array(archive['anchor']['final_object_matrix_world'])
                    record = archive[stem[3:]]
                    transform = np.linalg.inv(anchor) @ np.array(record['final_object_matrix_world'])
                    report = {'source': str(archive_path), 'source_sha256': digest(archive_path),
                              'registration': record.get('icp_stats')}
                else:
                    print(f'{scene}/{condition}: aligning {stem}', flush=True)
                    result = align_point_sets(cloud.points, reference, registration_points=4000, seed=0)
                    transform, report = result.transform, report_to_json(result)
                positions = transform_points(cloud.points, transform)
                clouds.append((positions, cloud.colors))
                methods[stem] = {'source': str(path), 'sha256': source_hash,
                                 'identity': identities[stem], 'source_points': len(positions), 'display_transform': transform.tolist(),
                                 'registration': report}
            conditions[condition] = (clouds, methods)
        camera_points = reference if args.group == 'outage' else conditions[next(iter(condition_labels))][0][0][0]
        cameras, view_settings = side_view_cameras(camera_points, yaw, elevation)
        if args.group == 'outage':
            # Keep partial rerenders in the existing full-RGB-D control's view.
            # Missing coverage can otherwise change the outage map's framing.
            control_path = media_root/reference_condition/'provenance.json'
            control = json.loads(control_path.read_text()) if control_path.exists() else {}
            display = control.get('display', {})
            records = display.get('cameras', [])
            records_hash = hashlib.sha256(json.dumps(records, separators=(',', ':')).encode()).hexdigest()
            if (control.get('scene') == scene and control.get('sample') == f'sample{sample}_0'
                    and control.get('reference_sha256') == reference_hash
                    and display.get('width') == WIDTH and display.get('height') == HEIGHT
                    and display.get('horizontal_fov_degrees') == 64
                    and len(records) == len(cameras)
                    and records_hash == display.get('camera_sequence_sha256')
                    and all(key in display for key in view_settings)):
                cameras = [(np.array(record['eye']), np.array(record['basis']), None, None) for record in records]
                view_settings = {key: display[key] for key in view_settings}
        camera_records = [{'eye': cam[0].tolist(), 'basis': cam[1].tolist()} for cam in cameras]
        camera_hash = hashlib.sha256(json.dumps(camera_records, separators=(',', ':')).encode()).hexdigest()
        for condition, (clouds, methods) in conditions.items():
            if args.conditions and condition not in args.conditions:
                continue
            output, posters = media_root/condition, poster_root/condition
            output.mkdir(parents=True, exist_ok=True)
            posters.mkdir(parents=True, exist_ok=True)
            provenance = {'condition': condition_labels[condition],
                          'dataset': 'ScanNet', 'scene': scene, 'sample': f'sample{sample}_0',
                          'source_scenario': condition, 'inference_rerun': False,
                          'alignment': f'Similarity display alignment to the same {reference_condition} Robust3R reference.',
                          'reference_sha256': reference_hash,
                          'renderer_sha256': digest(Path(__file__)), 'methods': methods,
                          'display': {'width': WIDTH, 'height': HEIGHT, 'fps': 12, 'frames': len(cameras),
                                      'point_cap': POINT_CAP, 'horizontal_fov_degrees': 64,
                                      'camera_sequence_sha256': camera_hash, 'cameras': camera_records,
                                      **view_settings,
                                      'camera': 'Identical framing, lens and orbit for every method and condition within a scene.',
                                      'appearance': 'Shared exposure gamma 0.86; two-sided normal lighting 0.88–1.0; light gray background.',
                                      'sampling': 'Radius-3 point splats at 1280×1600, Lanczos downsampling to 960×1200.',
                                      'geometry': 'Fixed archived predictions throughout; only the camera moves.'}}
            for (stem, _), (positions, colors) in zip(METHODS, clouds):
                if len(positions) > POINT_CAP:
                    indices = np.linspace(0, len(positions)-1, POINT_CAP, dtype=int)
                    positions, colors = positions[indices], colors[indices]
                colors = presentation_colors(positions, colors, cameras[0])
                presentation_image(positions, colors, cameras[0]).resize((640, 800), Image.LANCZOS).save(posters/(stem+'.webp'), quality=95)
                if args.preview_only:
                    continue
                temporary = output/(stem+'.tmp.mp4')
                command = [binary, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{WIDTH}x{HEIGHT}', '-r', '12', '-i', '-', '-an', *codec,
                           '-threads', '2', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary)]
                def frames():
                    for i, cam in enumerate(cameras):
                        if i % 24 == 0:
                            print(f'{scene}/{condition}/{stem}: rendering {i} / {len(cameras)}', flush=True)
                        yield presentation_image(positions, colors, cam).tobytes()
                encode_video(command, frames())
                temporary.replace(output/(stem+'.mp4'))
                print(f'{scene}/{condition}/{stem}: complete', flush=True)
            alignment = {'anchor': {'path': str(reference_path), 'sha256': reference_hash,
                                    'final_object_matrix_world': np.eye(4).tolist()},
                         **{stem[3:]: {'path': record['source'], 'sha256': record['sha256'],
                                      'final_object_matrix_world': record['display_transform'],
                                      'icp_stats': record['registration']} for stem, record in methods.items()}}
            (output/'alignment_transforms.json').write_text(json.dumps(alignment, indent=2)+'\n')
            (output/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(f'Matched {args.group} comparison renders complete.', flush=True)


if __name__ == '__main__':
    main()
