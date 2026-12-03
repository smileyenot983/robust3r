#!/usr/bin/env python3
"""Batch RGB-outage candidates; outputs never modify the project page.

See OUTAGE_CANDIDATES.md. Heavy model imports happen only in run/list modes.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'src')]
from render_teaser import render, font


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def outage_bounds(frames, interval):
    start, end = interval
    if not 0 < start < end < 1:
        raise ValueError('--outage must satisfy 0 < START < END < 1')
    first, stop = int(frames * start), int(frames * end)
    if not 0 < first < stop < frames:
        raise ValueError('Need at least one selected view before, during and after outage')
    return first, stop


def scene_name(dataset, index):
    position = index // getattr(dataset, 'num_seq', 1)
    if hasattr(dataset, 'scene_list'):
        return str(dataset.scene_list[position])
    if hasattr(dataset, 'scenes'):
        scene = dataset.scenes[position]
        if isinstance(scene, dict):
            return str(scene.get('name', scene.get('sequence', position)))
        return str(scene)
    return str(index)


def select_cloud(clouds, voxel):
    """Keep actual predictions, preferring received RGB within each voxel."""
    points = np.concatenate([c['positions'] for c in clouds])
    colors = np.concatenate([c['colors'] for c in clouds])
    confidence = np.concatenate([c['confidence'] for c in clouds])
    observed = np.concatenate([np.full(len(c['positions']), bool(c['rgb_available'])) for c in clouds])
    if len(points) and voxel > 0:
        cells = np.floor(points / voxel).astype(np.int64)
        # Structured keys avoid integer overflow for large/outdoor maps.
        keys = np.rec.fromarrays(cells.T, names='x,y,z')
        order = np.lexsort((-confidence, -observed.astype(np.int8), keys))
        keep = order[np.r_[True, keys[order][1:] != keys[order][:-1]]]
        points, colors = points[keep], colors[keep]
    return points, colors


def write_ply(path, points, colors):
    vertices = np.empty(len(points), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                                          ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    for i, key in enumerate(('x', 'y', 'z')):
        vertices[key] = points[:, i]
    for i, key in enumerate(('red', 'green', 'blue')):
        vertices[key] = colors[:, i]
    header = ('ply\nformat binary_little_endian 1.0\n'
              f'element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
    with path.open('wb') as stream:
        stream.write(header.encode('ascii'))
        vertices.tofile(stream)


def camera(points, yaw=0):
    low, high = np.quantile(points, [.02, .98], axis=0)
    target = (low + high) / 2
    radius = max(np.linalg.norm(high - low) / 2, .01)
    start = -target
    if np.linalg.norm(start) < 1e-6:
        start = np.array([0., 0., -1.])
    start = start / np.linalg.norm(start)
    a = np.deg2rad(yaw)
    rotation = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    eye = target + rotation @ start * (radius / np.sin(np.deg2rad(22)))
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, -1, 0])
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return eye, np.stack([right, -up, forward], axis=1), None, None


def map_image(points, colors, cam, width, height, cap):
    if not len(points):
        return Image.new('RGB', (width, height), '#ebeef1')
    if len(points) > cap:
        indices = np.linspace(0, len(points) - 1, cap, dtype=int)
        points, colors = points[indices], colors[indices]
    return render(points, colors, cam, width, height, point_radius=1)


def video_encoder(executable=None):
    """Prefer an installed x264 encoder; Conda FFmpeg may only have OpenH264."""
    candidates = [executable] if executable else [shutil.which('ffmpeg'), '/usr/bin/ffmpeg']
    openh264 = []
    diagnostics = []
    def usable(binary, options):
        # A listed encoder can still fail when Conda loads an incompatible library.
        command = [binary, '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo',
                   '-pix_fmt', 'rgb24', '-s', '64x64', '-r', '12', '-i', '-',
                   '-frames:v', '1', *options, '-pix_fmt', 'yuv420p', '-f', 'null', '-']
        probe = subprocess.run(command, input=bytes(64 * 64 * 3), capture_output=True)
        if probe.returncode == 0:
            return True
        diagnostics.append(f'{binary}: {probe.stderr.decode("utf-8", errors="replace").strip()}')
        return False
    for binary in dict.fromkeys(path for path in candidates if path):
        try:
            probe = subprocess.run([binary, '-hide_banner', '-encoders'], capture_output=True, text=True)
        except OSError as exc:
            diagnostics.append(f'{binary}: {exc}')
            continue
        encoders = {line.split()[1] for line in probe.stdout.splitlines()
                    if len(line.split()) >= 2 and line.split()[0].startswith('V')}
        if probe.returncode == 0 and 'libx264' in encoders:
            options = ['-c:v', 'libx264', '-preset', 'fast', '-crf', '21']
            if usable(binary, options):
                return binary, options
        if probe.returncode == 0 and 'libopenh264' in encoders:
            openh264.append(binary)
        diagnostics.append(f'{binary}: {probe.stderr.strip() or "no supported H.264 encoder"}')
    for binary in openh264:
        options = ['-c:v', 'libopenh264', '-b:v', '5M']
        if usable(binary, options):
            return binary, options
    raise RuntimeError('No FFmpeg with libx264 or libopenh264 found. Use --ffmpeg PATH or --no-video. '
                       + '; '.join(diagnostics))


def encode_video(command, frames):
    """Report FFmpeg's actual error when it closes the input pipe early."""
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as encoder:
            broken_pipe = False
            try:
                for frame in frames:
                    encoder.stdin.write(frame)
            except BrokenPipeError:
                broken_pipe = True
            finally:
                try:
                    encoder.stdin.close()
                except BrokenPipeError:
                    broken_pipe = True
                encoder.wait()
            if broken_pipe or encoder.returncode:
                errors.seek(0)
                detail = errors.read().decode('utf-8', errors='replace').strip()
                raise RuntimeError(f'Video encoding failed ({command[0]}, exit {encoder.returncode}): '
                                   f'{detail or "FFmpeg closed its input pipe"}. '
                                   'Predictions are saved; retry with render --ffmpeg PATH.')


def render_scene(folder, args):
    selected_encoder = None if args.no_video else video_encoder(getattr(args, 'ffmpeg', None))
    meta = json.loads((folder / 'run.json').read_text())
    clouds = []
    for i in range(len(meta['frames'])):
        with np.load(folder / f'cloud-{i:04d}.npz') as data:
            clouds.append({key: data[key] for key in data.files})
    final_points, final_colors = select_cloud(clouds, args.voxel)
    if not len(final_points):
        raise ValueError('No valid points survived filtering; lower --confidence and use a new output directory')
    np.savez_compressed(folder / 'final.npz', positions=final_points, colors=final_colors)
    write_ply(folder / 'final.ply', final_points, final_colors)
    sheet = Image.new('RGB', (1500, 720), 'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 12), f"{meta['dataset']} / {meta['scene']}", fill='#202a35', font=font(22, True))
    for column, yaw in enumerate((-35, 0, 35)):
        image = map_image(final_points, final_colors, camera(final_points, yaw), 500, 400, args.render_points)
        image.save(folder / f'view-{column}.jpg', quality=92)
        sheet.paste(image, (column * 500, 55))
        draw.text((column * 500 + 16, 465), f'Final outage-run map / yaw {yaw:+d} deg', fill='#202a35', font=font(18))
    n = len(clouds)
    for column, i in enumerate((0, (meta['outage'][0] + meta['outage'][1]) // 2, n - 1)):
        with Image.open(folder / f'input-{i:04d}.jpg') as source:
            image = source.copy()
        image.thumbnail((450, 155))
        sheet.paste(image, (column * 500 + 16, 515))
        draw.text((column * 500 + 16, 680), f"View {i+1}: {'RGB + depth' if meta['frames'][i]['rgb_available'] else 'depth only'}", fill='#526170', font=font(17))
    sheet.save(folder / 'preview.jpg', quality=90)
    meta['display'] = {'voxel': args.voxel, 'points': len(final_points), 'render_cap': args.render_points,
                       'colors': 'Received RGB only; missing RGB uses normal-shaded gray. No color transfer.',
                       'framing': '2nd–98th percentile bounds; display framing uses completed map.',
                       'video': False}
    write_json(folder / 'run.json', meta)
    if args.no_video:
        return
    binary, codec_options = selected_encoder
    print(f'  Video: {binary} / {codec_options[1]}', flush=True)
    command = [binary, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', '960x640', '-r', '12', '-i', '-', '-an', *codec_options,
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
               str(folder / 'preview.tmp.mp4')]
    def frames():
        def emit(points, colors, cam, frame, orbit=False):
            canvas = Image.new('RGB', (960, 640), 'white')
            draw = ImageDraw.Draw(canvas)
            title = 'Final reconstruction / same outage run' if orbit else 'RGB outage / depth remains available'
            draw.text((18, 12), title, fill='#202a35', font=font(24, True))
            draw.text((18, 48), f"{meta['dataset']} / {meta['scene']} / view {frame+1} of {n}", fill='#526170', font=font(17))
            canvas.paste(map_image(points, colors, cam, 700, 500, args.render_points), (250, 85))
            with Image.open(folder / f'input-{frame:04d}.jpg') as source:
                image = source.copy()
            image.thumbnail((220, 350))
            canvas.paste(image, (15, 105))
            draw.text((15, 85), 'Inputs: RGB / depth', fill='#526170', font=font(16))
            draw.text((18, 595), 'Gray: no observed RGB. One causal pass. Playback is illustrative.', fill='#526170', font=font(17))
            return canvas.tobytes()
        fixed_camera = camera(final_points)
        for i in range(n):
            points, colors = select_cloud(clouds[:i+1], args.voxel)
            for _ in range(2):
                yield emit(points, colors, fixed_camera, i)
        for yaw in np.r_[np.linspace(0, -40, 18), np.linspace(-40, 40, 36), np.linspace(40, 0, 18)]:
            yield emit(final_points, final_colors, camera(final_points, yaw), n-1, orbit=True)
    encode_video(command, frames())
    (folder / 'preview.tmp.mp4').replace(folder / 'preview.mp4')
    meta['display']['video'] = True
    write_json(folder / 'run.json', meta)


def gallery(output):
    output.mkdir(parents=True, exist_ok=True)
    scenes = []
    for path in sorted(output.glob('*/*/run.json')):
        meta = json.loads(path.read_text())
        base = quote(path.parent.relative_to(output).as_posix())
        label = html.escape(f"{meta['dataset']} / {meta['scene']}")
        attributes = {'value': base, 'data-dataset': meta['dataset']}
        for key, filename in [('cloud', 'final.ply'), ('preview', 'preview.jpg'),
                              ('video', 'preview.mp4')]:
            attributes[f'data-{key}'] = str((path.parent / filename).is_file()).lower()
        attributes['data-views'] = str(all((path.parent / f'view-{i}.jpg').is_file() for i in range(3))).lower()
        attrs = ' '.join(f'{key}="{html.escape(str(value), quote=True)}"' for key, value in attributes.items())
        scenes.append(f'<option {attrs}>{label}</option>')
    errors = []
    for path in sorted(output.glob('**/error.json')):
        failure = json.loads(path.read_text())
        errors.append(f"<li>{html.escape(str(path.parent.relative_to(output)))}: {html.escape(failure['error'])}</li>")
    failures = (f'<details class="errors"><summary>Unavailable or failed ({len(errors)})</summary>'
                f'<ul>{"".join(errors)}</ul></details>') if errors else ''
    template = (HERE / 'outage_viewer.html').read_text()
    document = template.replace('__SCENE_OPTIONS__', '\n'.join(scenes)).replace('__ERRORS__', failures)
    (output / 'outage_viewer.js').write_bytes((HERE / 'outage_viewer.js').read_bytes())
    (output / 'index.html').write_text(document)


def export_scene(adapter, batch, folder, args, identity):
    import torch
    from eval.benchmark.launch import _ensure_blind3r_fields, _move_batch_to_device
    from eval.benchmark.blind3r_prior_scenarios import apply_scenario
    from dust3r.inference import inference_precision_context
    from matplotlib import colormaps

    def array(value):
        return value.detach().float().cpu().numpy()

    first, stop = outage_bounds(len(batch), args.outage)
    _ensure_blind3r_fields(batch)
    _move_batch_to_device(batch, args.device)
    apply_scenario(batch, 'rgb_depth', seed=args.seed)
    for i, view in enumerate(batch):
        present = not first <= i < stop
        view['img_mask'] = torch.full_like(view['img_mask'], present, dtype=torch.bool)
        if not present:
            # Mask is the model interface; additionally erase pixels as defense against accidental use.
            view['img'].zero_()
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()
    start = time.monotonic()
    with torch.inference_mode(), inference_precision_context(args.precision, torch.device(args.device)):
        result = adapter.predict(batch)
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    if len(result.predictions) != len(batch):
        raise ValueError('Prediction count does not match selected views')
    depth_inputs = [array(v.get('depthmap_prior', v['depthmap'])) for v in batch]
    positive = np.concatenate([depth[np.isfinite(depth) & (depth > 0)] for depth in depth_inputs])
    depth_max = float(np.quantile(positive, .98)) if len(positive) else 1.
    depth_max = max(depth_max, 1e-6)
    records = []
    for i, (view, prediction) in enumerate(zip(batch, result.predictions)):
        present = bool(view['img_mask'][0])
        rgb = np.clip((array(view['img'])[0].transpose(1, 2, 0) + 1) * 127.5, 0, 255).astype('uint8')
        depth = array(view.get('depthmap_prior', view['depthmap']))[0]
        depth_rgb = (colormaps['viridis'](np.clip(np.nan_to_num(depth) / depth_max, 0, 1))[..., :3] * 255).astype('uint8')
        depth_rgb[~np.isfinite(depth) | (depth <= 0)] = [30, 35, 43]
        rgb_image = Image.fromarray(rgb)
        if not present:
            rgb_image = Image.new('RGB', rgb_image.size, '#1d2b3c')
            ImageDraw.Draw(rgb_image).text((12, 12), 'RGB WITHHELD', fill='white', font=font(22, True))
        panel = Image.new('RGB', (rgb.shape[1], rgb.shape[0] * 2))
        panel.paste(rgb_image, (0, 0)); panel.paste(Image.fromarray(depth_rgb), (0, rgb.shape[0]))
        panel.save(folder / f'input-{i:04d}.jpg', quality=88)
        points = array(prediction['pts3d_in_other_view'])[0]
        confidence = array(prediction['conf'])[0]
        dx = np.gradient(points, axis=1); dy = np.gradient(points, axis=0)
        normals = np.cross(dx, dy)
        normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
        valid = np.isfinite(points).all(-1) & np.isfinite(confidence) & (confidence >= args.confidence)
        valid &= (np.linalg.norm(points, axis=-1) > 1e-6) & np.isfinite(normals).all(-1)
        sampled = np.zeros_like(valid); sampled[::args.stride, ::args.stride] = True
        valid &= sampled
        colors = rgb.copy()
        if not present:
            shade = .55 + .45 * np.abs(normals @ np.array([.3, -.7, -.64]))
            colors = np.clip(np.array([190, 198, 207]) * shade[..., None], 0, 255).astype('uint8')
        np.savez_compressed(folder / f'cloud-{i:04d}.npz', positions=points[valid], colors=colors[valid],
                            confidence=confidence[valid], rgb_available=present)
        records.append({'view': i+1, 'source': str(view.get('instance', [''])[0]),
                        'label': str(view.get('label', [''])[0]), 'rgb_available': present,
                        'points': int(valid.sum())})
    meta = {**identity, 'frames': records, 'outage': [first, stop], 'outage_indexing': 'zero-based, half-open selected-view interval',
            'inference_seconds': elapsed, 'settings': adapter.model_settings(), 'depth_color_max': depth_max,
            'camera_priors': False, 'depth_available': True, 'raw_complete': True,
            'selection': ('Uniform ordered positions across all available loader frames, including both endpoints.'
                          if identity.get('sample_from') is None else
                          'Loader-selected ordered views from first sample_from frames; source IDs recorded per view.'),
            'geometry': 'Predicted global points only; no ground-truth alignment, completion or clean-run substitution.'}
    write_json(folder / 'run.json', meta)


def batch_run(args):
    import yaml
    import torch
    from torch.utils.data._utils.collate import default_collate
    from eval.benchmark.dataset_registry import build_datasets
    from eval.benchmark.adapters import create_adapter

    os.environ.setdefault('RGBD_ROOT', '/workspace/data1/eval_cuter')
    os.environ.setdefault('SCANNET_ROOT', '/workspace/data1/scans_test_prepared')
    def expand(value):
        if isinstance(value, str):
            return os.path.expandvars(value)
        if isinstance(value, dict):
            return {key: expand(item) for key, item in value.items()}
        if isinstance(value, list):
            return [expand(item) for item in value]
        return value
    config = expand(yaml.safe_load(args.config.read_text()))
    entries = config['datasets']
    names = list(entries) if args.datasets == 'all' else args.datasets.split(',')
    if not names or set(names) - set(entries):
        raise ValueError(f'Unknown datasets; available: {list(entries)}')
    overrides = {}
    for item in args.cutoff:
        name, value = item.split('=', 1)
        if name not in entries:
            raise ValueError(f'Unknown cutoff dataset {name}')
        overrides[name] = None if value == 'all' else int(value)
    checkpoint = args.checkpoint.resolve()
    if args.command == 'run' and not args.no_video:
        video_encoder(getattr(args, 'ffmpeg', None))
    checkpoint_hash = digest(checkpoint) if args.command == 'run' else None
    adapter = None
    failures = 0
    torch.set_num_threads(4)
    for name in names:
        dataset_out = args.output / name
        entry = dict(entries[name])
        default_cutoff = entry.pop('sample_from', 'all')
        if default_cutoff == 'all':
            default_cutoff = None
        cutoff = overrides.get(name, default_cutoff)
        scene_glob = entry.pop('scene_glob', None)
        if cutoff is not None and cutoff < args.frames:
            raise ValueError(f'{name}: sample_from must be >= --frames')
        try:
            dataset = build_datasets({'datasets': {name: entry}}, [name], {}, size=args.size,
                                     num_views=cutoff, seq_length=args.frames)[name]
            if scene_glob:
                if not hasattr(dataset, 'scene_list'):
                    raise ValueError('scene_glob requires a scene_list-based loader')
                dataset.scene_list = [p.name for p in sorted(Path(entry['root']).glob(scene_glob)) if p.is_dir()]
            if not len(dataset):
                raise ValueError('No prepared sequences discovered')
            if args.command == 'run':
                (dataset_out / 'error.json').unlink(missing_ok=True)
        except Exception as exc:
            failures += 1
            print(f'{name}: unavailable: {exc}', flush=True)
            if args.command == 'run':
                dataset_out.mkdir(parents=True, exist_ok=True)
                write_json(dataset_out / 'error.json', {'error': f'{type(exc).__name__}: {exc}', 'traceback': traceback.format_exc()})
                gallery(args.output)
            continue
        selected = [(i, scene_name(dataset, i)) for i in range(len(dataset))]
        selected = [(i, scene) for i, scene in selected if fnmatch.fnmatchcase(scene, args.scene)]
        if args.limit is not None:
            selected = selected[:args.limit]
        if not selected:
            print(f'{name}: no scenes match {args.scene!r}', flush=True)
        for index, scene in selected:
            print(f'{name}[{index}] {scene}', flush=True)
            if args.command == 'list':
                continue
            slug = ''.join(c if c.isalnum() or c in '-_.' else '_' for c in scene)[:100]
            folder = dataset_out / f'{index:05d}-{slug}'
            folder.mkdir(parents=True, exist_ok=True)
            identity = {'dataset': name, 'scene': scene, 'dataset_index': index,
                        'dataset_config': entry, 'scene_glob': scene_glob, 'sample_from': cutoff, 'checkpoint': str(checkpoint),
                        'checkpoint_sha256': checkpoint_hash, 'script_sha256': digest(Path(__file__)),
                        'parameters': {key: getattr(args, key) for key in ('frames', 'outage', 'size', 'seed', 'confidence', 'stride', 'precision', 'model_update_type')}}
            inference_settings = {key: value for key, value in identity.items() if key != 'script_sha256'}
            fingerprint = hashlib.sha256(json.dumps(inference_settings, sort_keys=True).encode()).hexdigest()
            identity['fingerprint'] = fingerprint
            batch = None
            try:
                saved = json.loads((folder / 'run.json').read_text()) if (folder / 'run.json').exists() else None
                # Rendering fixes must not invalidate costly saved predictions.
                # This also accepts earlier manifests whose hash included the whole script.
                if saved and any(saved.get(key) != value for key, value in inference_settings.items()):
                    raise ValueError('Settings differ from existing run; choose another --output directory')
                if not saved:
                    torch.manual_seed(args.seed); np.random.seed(args.seed)
                    dataset._rng = np.random.default_rng(args.seed)
                    batch = list(default_collate([dataset[index]]))
                    if len(batch) != args.frames:
                        raise ValueError(f'Loader returned {len(batch)} views, expected {args.frames}')
                    if adapter is None:
                        adapter = create_adapter('Blind3r', str(checkpoint), args.device,
                                                 model_update_type=args.model_update_type, fast_inference=True,
                                                 fully_recurrent=True, revisit=1)
                    export_scene(adapter, batch, folder, args, identity)
                    del batch
                display = (saved or {}).get('display', {})
                if (not (folder / 'preview.jpg').exists() or display.get('voxel') != args.voxel
                        or display.get('render_cap') != args.render_points
                        or (not args.no_video and not saved_video(folder))):
                    render_scene(folder, args)
                (folder / 'error.json').unlink(missing_ok=True)
            except Exception as exc:
                failures += 1
                print(f'  FAILED: {type(exc).__name__}: {exc}', flush=True)
                write_json(folder / 'error.json', {'error': f'{type(exc).__name__}: {exc}', 'traceback': traceback.format_exc()})
            finally:
                batch = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gallery(args.output)
    print(f'{failures} unavailable/failed entries.', flush=True)
    if args.command == 'run':
        print(f'Gallery: {args.output / "index.html"}', flush=True)
    return 1 if failures else 0


def saved_video(folder):
    meta = json.loads((folder / 'run.json').read_text())
    return meta.get('display', {}).get('video', False) and (folder / 'preview.mp4').exists()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['list', 'run', 'render', 'gallery'])
    parser.add_argument('--config', type=Path, default=HERE / 'outage_datasets.yaml')
    parser.add_argument('--datasets', default='all', help='all or comma-separated config keys')
    parser.add_argument('--output', type=Path, default=REPO / 'eval_results/outage_candidates')
    parser.add_argument('--run-dir', type=Path, help='Single existing scene directory for render')
    parser.add_argument('--scene', default='*', help='Shell-style scene-name glob; quote it')
    parser.add_argument('--limit', type=int, help='Maximum sequences per dataset')
    parser.add_argument('--frames', type=int, default=40)
    parser.add_argument('--cutoff', action='append', default=[], metavar='DATASET=N|all', help='Use all frames (default), or restrict a dataset to its first N frames')
    parser.add_argument('--outage', type=float, nargs=2, default=[.25, .75], metavar=('START', 'END'), help='Fractions of selected sequence, default middle half')
    parser.add_argument('--checkpoint', type=Path, default=REPO / 'weights/checkpoint_v64_bcore1.pth')
    parser.add_argument('--model-update-type', default='cut3r')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--precision', choices=['fp32', 'tf32', 'bf16', 'fp16'], default='tf32')
    parser.add_argument('--size', type=int, choices=[224, 512], default=512)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--confidence', type=float, default=2.5)
    parser.add_argument('--stride', type=int, default=4, help='Pixel subsampling for saved point clouds')
    parser.add_argument('--voxel', type=float, default=.008, help='Display/export voxel size in dataset units; 0 disables')
    parser.add_argument('--render-points', type=int, default=150000)
    parser.add_argument('--no-video', action='store_true', help='Only viewpoint sheets and PLY; render video later')
    parser.add_argument('--ffmpeg', default=os.environ.get('OUTAGE_FFMPEG'),
                        help='FFmpeg executable; auto-detect a compatible installed H.264 encoder by default')
    args = parser.parse_args()
    if args.frames < 4 or args.stride < 1 or args.render_points < 1 or args.voxel < 0 or (args.limit is not None and args.limit < 1):
        parser.error('Invalid frame count, stride, render cap, voxel size or limit')
    outage_bounds(args.frames, args.outage)
    if args.command in ('run', 'list'):
        return batch_run(args)
    failures = 0
    if args.command == 'render':
        folders = [args.run_dir] if args.run_dir else [p.parent for p in sorted(args.output.glob('*/*/run.json'))]
        for folder in folders:
            try:
                render_scene(folder, args)
                (folder / 'error.json').unlink(missing_ok=True)
            except Exception as exc:
                failures += 1
                print(f'{folder}: FAILED: {exc}', flush=True)
                if folder.is_dir():
                    write_json(folder / 'error.json', {'error': f'{type(exc).__name__}: {exc}', 'traceback': traceback.format_exc()})
            gallery(args.output)
    gallery(args.output)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
