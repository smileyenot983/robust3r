#!/usr/bin/env python3
"""Export lazy-loaded XYZRGB previews using the videos' exact display transforms."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from render_full_rgbd_comparison import ROOT, METHODS, SCENES, digest, read_ascii_ply, transform_points, presentation_colors
from outage_candidates import write_ply

POINT_CAP = 150000
CASES = {
    'baddepth': ['rgb_corrupt_depth_strong', 'rgb_corrupt_depth_medium', 'rgb_only'],
    'baddepth2': ['rgb_corrupt_depth_strong', 'rgb_corrupt_depth_medium', 'rgb_only'],
    'badpose': ['rgb_corrupt_poseintr_strong', 'rgb_corrupt_poseintr_medium', 'rgb_only'],
    'badpose2': ['rgb_corrupt_poseintr_strong', 'rgb_corrupt_poseintr_medium', 'rgb_only'],
    'norgb/scene0709_00': ['midskip', 'rgb_depth'],
    'norgb/scene0717_00': ['midskip', 'rgb_depth'],
}
OUTPUT = ROOT/'static/data/comparisons'


def export_case(folder, condition):
    provenance_path = ROOT/'robust3r_renders'/folder/condition/'provenance.json'
    data = json.loads(provenance_path.read_text())
    sample = int(data['sample'].removeprefix('sample').split('_')[0])
    assert SCENES[sample][0] == data['scene']
    cameras = data['display']['cameras']
    camera_hash = hashlib.sha256(json.dumps(cameras, separators=(',', ':')).encode()).hexdigest()
    assert camera_hash == data['display']['camera_sequence_sha256']
    camera = (np.array(cameras[0]['eye']), np.array(cameras[0]['basis']), None, None)
    destination = OUTPUT/folder/condition
    destination.mkdir(parents=True, exist_ok=True)
    methods = []
    for stem, _ in METHODS:
        record = data['methods'][stem]
        source = Path(record['source'])
        assert source.name == data['sample']+'.ply' and source.parent.name == condition
        assert digest(source) == record['sha256']
        cloud = read_ascii_ply(source)
        assert len(cloud.points) == record['source_points']
        transform = np.array(record['display_transform'])
        positions = transform_points(cloud.points, transform)
        indices = np.linspace(0, len(positions)-1, min(len(positions), POINT_CAP), dtype=int)
        positions, colors = positions[indices], cloud.colors[indices]
        colors = presentation_colors(positions, colors, camera)
        temporary = destination/(stem+'.tmp.ply')
        write_ply(temporary, positions, colors)
        sha = digest(temporary)
        filename = stem+'.'+sha[:12]+'.ply'
        temporary.replace(destination/filename)
        methods.append({'name': stem[3:], 'file': str((destination/filename).relative_to(ROOT)),
                        'sha256': sha, 'points': len(positions), 'source': str(source),
                        'source_sha256': record['sha256'], 'source_points': len(cloud.points),
                        'display_transform': record['display_transform']})
    case = {'scene': data['scene'], 'sample': data['sample'], 'condition': data['condition'],
            'reference_sha256': data['reference_sha256'], 'provenance_sha256': digest(provenance_path),
            'camera_sequence_sha256': camera_hash, 'cameras': cameras,
            'target': data['display']['target'], 'up': data['display']['up'],
            'horizontal_fov_degrees': data['display']['horizontal_fov_degrees'],
            'fps': data['display']['fps'], 'methods': methods,
            'preview': 'Deterministic subsampling of aligned archived predictions; shared video exposure and surface lighting.'}
    (destination/'case.json').write_text(json.dumps(case, separators=(',', ':'))+'\n')
    print(folder, condition, [method['points'] for method in methods], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folders', nargs='+', choices=CASES)
    parser.add_argument('--catalog-only', action='store_true')
    args = parser.parse_args()
    if not args.catalog_only:
        for folder in args.folders or CASES:
            for condition in CASES[folder]:
                export_case(folder, condition)
    if args.catalog_only or not args.folders:
        catalog = {'version': 1, 'point_cap': POINT_CAP, 'cases': {}}
        for folder, conditions in CASES.items():
            for condition in conditions:
                case = json.loads((OUTPUT/folder/condition/'case.json').read_text())
                assert digest(ROOT/'robust3r_renders'/folder/condition/'provenance.json') == case['provenance_sha256'], f'Re-export {folder}/{condition}: its video provenance changed.'
                for method in case['methods']:
                    assert digest(ROOT/method['file']) == method['sha256']
                catalog['cases']['robust3r_renders/'+folder+'/'+condition+'/'] = case
        raw = json.dumps(catalog, separators=(',', ':'))+'\n'
        sha = hashlib.sha256(raw.encode()).hexdigest()[:12]
        path = OUTPUT/('catalog.'+sha+'.json')
        path.write_text(raw)
        print(path.relative_to(ROOT), flush=True)


if __name__ == '__main__':
    main()
