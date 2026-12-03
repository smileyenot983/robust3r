#!/usr/bin/env python3
"""Render the selected outage runs for the project-page teaser; no inference."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from outage_candidates import camera, select_cloud, video_encoder
from render_teaser import font, render

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT.parent / 'eval_results/outage_candidates'
SOURCES = [('scannet/00053-scene0760_00', 'ScanNet office · scene0760_00'),
           ('scannet/00031-scene0738_00', 'ScanNet bedroom · scene0738_00'),
           ('scannet/00026-scene0733_00', 'ScanNet living room · scene0733_00')]
FPS = 12
MAIN_BUILD_FRAMES = 80
MAIN_ORBIT_FRAMES = 72
SUPPORT_FRAMES = 48
POINT_CAP = 300000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_camera(points, width, height, extra_points=None):
    """Fit the central map across the whole orbit, holding target/distance fixed."""
    low, high = np.quantile(points, [.02, .98], axis=0)
    target = (low + high) / 2
    core = points[np.all((points >= low) & (points <= high), axis=1)]
    if not len(core):
        core = points
    core = core[::max(1, len(core) // 20000)]
    if extra_points is not None:
        core = np.concatenate([core, extra_points])
    focal = width / (2 * np.tan(np.deg2rad(64) / 2))
    distance = .2
    for yaw in np.linspace(-32, 32, 17):
        _, basis, _, _ = camera(points, yaw)
        q = (core - target) @ basis
        distance = max(distance, np.max(np.abs(q[:, 0]) * focal / (width * .44) - q[:, 2]),
                       np.max(np.abs(q[:, 1]) * focal / (height * .43) - q[:, 2]),
                       .11 - np.min(q[:, 2]))
    def at(yaw=0):
        _, basis, _, _ = camera(points, yaw)
        return target - basis[:, 2] * distance, basis, None, None
    return at


def load_scenes():
    scenes = []
    for relative, title in SOURCES:
        folder = RESULTS / relative
        meta = json.loads((folder / 'run.json').read_text())
        with np.load(folder / 'final.npz') as data:
            points, colors = data['positions'].copy(), data['colors'].copy()
        scenes.append({'folder': folder, 'title': title, 'meta': meta,
                       'positions': points, 'colors': colors})
    main = scenes[0]
    camera_path = ROOT/'static/data/experiments/outage-cameras.json'
    cameras = json.loads(camera_path.read_text())
    if cameras['scene'] != main['meta']['scene'] or cameras['run_json_sha256'] != sha(main['folder']/'run.json'):
        raise ValueError('Camera export does not match the main teaser run')
    main['cameras'] = np.array([frame['camera_to_world'] for frame in cameras['frames']])
    main['camera_source'] = cameras
    main['camera_size'] = float(np.max(np.quantile(main['positions'], .98, axis=0)-np.quantile(main['positions'], .02, axis=0))*.035)
    main['clouds'] = []
    for i in range(len(main['meta']['frames'])):
        with np.load(main['folder'] / f'cloud-{i:04d}.npz') as data:
            main['clouds'].append({key: data[key] for key in data.files})
    # Prefix geometry and colors must end at exactly the selected saved map.
    points, colors = select_cloud(main['clouds'], main['meta']['display']['voxel'])
    if not np.array_equal(points, main['positions']) or not np.array_equal(colors, main['colors']):
        raise ValueError('Saved final map differs from the exported causal prefixes')
    camera_points = np.concatenate([camera_frustum(pose, main['camera_size']) for pose in main['cameras']])
    main['desktop_camera'] = fit_camera(points, 1240, 690, camera_points)
    main['mobile_camera'] = fit_camera(points, 672, 630, camera_points)
    for scene in scenes[1:]:
        scene['desktop_camera'] = fit_camera(scene['positions'], 740, 670)
        scene['mobile_camera'] = fit_camera(scene['positions'], 672, 445)
    return scenes


def camera_frustum(pose, size):
    corners = np.array([[-.7, -.5, 1], [.7, -.5, 1], [.7, .5, 1], [-.7, .5, 1]])*size
    corners = corners @ pose[:3, :3].T + pose[:3, 3]
    segments = []
    for i in range(4):
        segments.extend([pose[:3, 3], corners[i], corners[i], corners[(i+1)%4]])
    return np.array(segments)


def overlay_cameras(image, cam, poses, size):
    eye, basis, _, _ = cam
    focal = image.width/(2*np.tan(np.deg2rad(64)/2))
    def project(points):
        q = (points-eye) @ basis
        return q[:, :2]/np.maximum(q[:, 2:], .1)*focal+[image.width/2, image.height/2], q[:, 2] > .1
    draw = ImageDraw.Draw(image)
    centers = poses[:, :3, 3]
    xy, valid = project(centers)
    width = 4 if image.width > 900 else 3
    for i in range(1, len(centers)):
        if valid[i-1] and valid[i]:
            draw.line([tuple(xy[i-1]), tuple(xy[i])], fill='#e58a25', width=width)
    for point in xy[valid]:
        x, y = point
        draw.ellipse((x-2, y-2, x+2, y+2), fill='#e58a25')
    lines, visible = project(camera_frustum(poses[-1], size))
    for i in range(0, len(lines), 2):
        if visible[i] and visible[i+1]:
            draw.line([tuple(lines[i]), tuple(lines[i+1])], fill='#007fb6', width=width)
    if valid[-1]:
        x, y = xy[-1]
        draw.ellipse((x-6, y-6, x+6, y+6), fill='#007fb6', outline='white', width=2)


def draw_map(scene, points, colors, size, yaw, mobile=False, frame=None):
    if len(points) > POINT_CAP:
        indices = np.linspace(0, len(points)-1, POINT_CAP, dtype=int)
        points, colors = points[indices], colors[indices]
    cam = scene['mobile_camera' if mobile else 'desktop_camera'](yaw)
    image = render(points, colors, cam, *size, point_radius=1 if mobile else 2)
    if frame is not None:
        overlay_cameras(image, cam, scene['cameras'][:frame+1], scene['camera_size'])
    return image


def main_frame(scene, points, colors, frame, yaw=0, orbit=False):
    meta = scene['meta']
    received = meta['frames'][frame]['rgb_available']
    state = 'RGB withheld' if not received else ('RGB restored' if frame >= meta['outage'][1] else 'RGB available')
    stage = 'Final outage-run map · camera orbit' if orbit else f'{state} · view {frame+1} / {len(meta["frames"])}'
    with Image.open(scene['folder'] / f'input-{frame:04d}.jpg') as source:
        rgb = source.crop((0, 0, source.width, source.height//2))
        depth = source.crop((0, source.height//2, source.width, source.height))
    desktop = Image.new('RGB', (1600, 1000), 'white')
    draw = ImageDraw.Draw(desktop)
    draw.text((34, 20), 'RGB disappears. Reconstruction continues.', fill='#202a35', font=font(34, True))
    draw.text((34, 76), scene['title'] + ' · One causal pass · Depth always available', fill='#526170', font=font(22))
    draw.text((310, 134), stage, fill='#214f9d', font=font(25, True))
    for label, image, top in [('RGB input', rgb, 177), ('Depth input', depth, 457)]:
        draw.text((34, top-42), label, fill='#202a35', font=font(23, True))
        desktop.paste(image.resize((240, 180)), (34, top))
    draw.text((34, 670), f'Depth: 0–{meta["depth_color_max"]:.1f} m', fill='#526170', font=font(19))
    draw.text((34, 726), state, fill='#214f9d' if not received else '#246436', font=font(22, True))
    draw.text((34, 764), 'Depth stays available', fill='#526170', font=font(19))
    desktop.paste(draw_map(scene, points, colors, (1240, 690), yaw, frame=frame), (310, 177))
    for i in range(len(meta['frames'])):
        x = 310 + i*31
        color = '#559ee5' if not meta['frames'][i]['rgb_available'] else '#6b9b77'
        draw.rounded_rectangle((x, 899, x+25, 911), radius=2, fill=color if i <= frame else '#e2e7ec')
    draw.text((310, 924), 'RGB + depth', fill='#526170', font=font(18))
    draw.text((620, 924), 'Depth only', fill='#214f9d', font=font(18, True))
    draw.text((1240, 924), 'RGB + depth', fill='#526170', font=font(18))
    draw.text((34, 970), 'Gray: no observed RGB · Orange: camera path · Blue: current camera · Illustrative timing', fill='#526170', font=font(18))
    mobile = Image.new('RGB', (720, 1260), 'white')
    md = ImageDraw.Draw(mobile)
    md.text((24, 20), 'Reconstructing through RGB dropout', fill='#202a35', font=font(28, True))
    md.text((24, 70), scene['title'].split(' · ')[0] + f' · {len(meta["frames"])} views · One causal pass', fill='#526170', font=font(21))
    for label, image, left in [('RGB input', rgb, 24), ('Depth input', depth, 370)]:
        md.text((left, 123), label, fill='#202a35', font=font(23, True))
        mobile.paste(image.resize((300, 225)), (left, 164))
    md.text((24, 421), 'Final map · camera orbit' if orbit else f'{state} · view {frame+1} / 40', fill='#214f9d', font=font(26, True))
    mobile.paste(draw_map(scene, points, colors, (672, 630), yaw, True, frame), (24, 472))
    md.text((24, 1134), 'Orange: camera path · Blue: current camera', fill='#526170', font=font(20))
    md.text((24, 1180), 'Gray: no observed RGB · Depth always available', fill='#526170', font=font(20))
    return desktop, mobile


def support_frame(scenes, yaw):
    desktop = Image.new('RGB', (1600, 1000), 'white')
    mobile = Image.new('RGB', (720, 1260), 'white')
    draw, md = ImageDraw.Draw(desktop), ImageDraw.Draw(mobile)
    draw.text((34, 20), 'More scenes. The same RGB-outage protocol.', fill='#202a35', font=font(34, True))
    draw.text((34, 76), 'Separate runs · RGB withheld on views 11–30 · Depth available throughout', fill='#526170', font=font(22))
    md.text((24, 20), 'More RGB-outage reconstructions', fill='#202a35', font=font(29, True))
    md.text((24, 70), 'Separate runs · Same 40-view protocol', fill='#526170', font=font(21))
    for i, scene in enumerate(scenes):
        x, y = 40+i*780, 155+i*515
        draw.text((x, 143), scene['title'], fill='#214f9d', font=font(23, True))
        desktop.paste(draw_map(scene, scene['positions'], scene['colors'], (740, 670), yaw), (x, 193))
        md.text((24, y-38), scene['title'], fill='#214f9d', font=font(21, True))
        mobile.paste(draw_map(scene, scene['positions'], scene['colors'], (672, 445), yaw, True), (24, y))
    draw.text((34, 923), 'Final maps stay fixed; only the camera moves. Gray geometry has no observed RGB.', fill='#526170', font=font(22))
    md.text((24, 1167), 'Fixed final maps · Camera orbit', fill='#526170', font=font(21))
    return desktop, mobile


def package(scenes):
    main = scenes[0]
    metadata = {'purpose': 'RGB-outage teaser from saved geometry with camera poses recovered by an exact same-checkpoint replay.',
                'main_scene': main['title'], 'sources': [],
                'cameras': main['camera_source'],
                'display': {'fps': FPS, 'frames': MAIN_BUILD_FRAMES+MAIN_ORBIT_FRAMES+SUPPORT_FRAMES,
                            'main_orbit_start_seconds': MAIN_BUILD_FRAMES/FPS,
                            'supporting_scenes_start_seconds': (MAIN_BUILD_FRAMES+MAIN_ORBIT_FRAMES)/FPS,
                            'render_point_cap': POINT_CAP, 'geometry_during_orbit': 'Fixed final map for each labeled run.',
                            'colors': 'Saved received-RGB colors and normal-shaded gray; no color transfer.',
                            'framing': 'Central 2nd–98th percentile map bounds; fixed target and distance during each orbit.',
                            'render_script_sha256': sha(Path(__file__))}}
    for scene in scenes:
        metadata['sources'].append({'title': scene['title'], 'path': str(scene['folder'].relative_to(ROOT.parent)),
                                    'run_json_sha256': sha(scene['folder']/'run.json'),
                                    'final_ply_sha256': sha(scene['folder']/'final.ply'), 'run': scene['meta']})
    data_dir = ROOT/'static/data/experiments'
    (data_dir/'outage-teaser.json').write_text(json.dumps(metadata, indent=2)+'\n')
    indices = np.linspace(0, len(main['positions'])-1, min(len(main['positions']), 200000), dtype=int)
    xyz = main['positions'][indices].copy()
    xyz[:, 1:] *= -1
    # Center the browser preview using the same central bounds as the video.
    low, high = np.quantile(xyz, [.02, .98], axis=0)
    camera_poses = main['cameras'].copy()
    camera_poses[:, 1:3, :] *= -1
    low = np.minimum(low, camera_poses[:, :3, 3].min(axis=0))
    high = np.maximum(high, camera_poses[:, :3, 3].max(axis=0))
    data = {'scene': main['title'], 'positions': np.round(xyz, 4).reshape(-1).tolist(),
            'colors': main['colors'][indices].reshape(-1).tolist(), 'source_points': len(main['positions']),
            'displayed_points': len(indices), 'bounds': {'center': ((low+high)/2).tolist(),
                                                       'radius': float(max((high-low)/2)*1.12)},
            'cameras': [{'view': frame['view'], 'rgb_available': frame['rgb_available'], 'camera_to_world': pose.tolist()}
                        for frame, pose in zip(main['meta']['frames'], camera_poses)],
            'camera_size': main['camera_size'],
            'provenance': 'outage-teaser.json'}
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False)
    (data_dir/'outage-final.json').write_text(payload)
    (data_dir/'outage-final.js').write_text('window.robust3rExperiments=window.robust3rExperiments||{};window.robust3rExperiments["outage-final"]='+payload+';\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ffmpeg', default='/usr/bin/ffmpeg')
    args = parser.parse_args()
    binary, codec = video_encoder(args.ffmpeg)
    scenes = load_scenes()
    main_scene = scenes[0]
    image_dir = ROOT/'static/images/experiments'
    media_dir = ROOT/'static/media'
    with tempfile.TemporaryDirectory(prefix='robust3r-outage-teaser-') as temporary:
        folders = [Path(temporary)/'desktop', Path(temporary)/'mobile']
        for folder in folders:
            folder.mkdir()
        def save(index, frames):
            for folder, image in zip(folders, frames):
                image.save(folder/f'{index:04d}.png')
            if index == MAIN_BUILD_FRAMES+MAIN_ORBIT_FRAMES//2:
                frames[0].save(image_dir/'outage-teaser.webp', quality=93)
                frames[1].save(image_dir/'outage-teaser-mobile.webp', quality=93)
            if index % 20 == 0:
                print(f'Rendered teaser frame {index} / 200', flush=True)
        for frame in range(len(main_scene['clouds'])):
            points, colors = select_cloud(main_scene['clouds'][:frame+1], main_scene['meta']['display']['voxel'])
            save(frame*2, main_frame(main_scene, points, colors, frame))
            for folder in folders:
                shutil.copyfile(folder/f'{frame*2:04d}.png', folder/f'{frame*2+1:04d}.png')
        for i, yaw in enumerate(-32*np.sin(np.linspace(0, 2*np.pi, MAIN_ORBIT_FRAMES))):
            save(MAIN_BUILD_FRAMES+i, main_frame(main_scene, main_scene['positions'], main_scene['colors'], 39, float(yaw), True))
        for i, yaw in enumerate(-25*np.sin(np.linspace(0, 2*np.pi, SUPPORT_FRAMES))):
            save(MAIN_BUILD_FRAMES+MAIN_ORBIT_FRAMES+i, support_frame(scenes[1:], float(yaw)))
        for folder, suffix in zip(folders, ['', '-mobile']):
            destination = media_dir/f'outage-teaser{suffix}.mp4'
            temporary_video = media_dir/f'outage-teaser{suffix}.tmp.mp4'
            subprocess.run([binary, '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', str(folder/'%04d.png'),
                            '-an', *codec, '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary_video)], check=True)
            temporary_video.replace(destination)
            print(f'Encoded {destination}', flush=True)
    package(scenes)
    print('Complete: selected saved outage runs, desktop/mobile videos, posters and matching 3D preview.', flush=True)


if __name__ == '__main__':
    main()
