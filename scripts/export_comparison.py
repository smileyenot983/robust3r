#!/usr/bin/env python3
"""Package the existing, jointly framed camera-corruption clouds for the browser."""
from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
meta=json.loads((ROOT/'robust3r_renders/badpose2/rgb_corrupt_poseintr_strong/alignment_transforms.json').read_text())
clouds={};sources={}
for method in ['Robust3R','MapAnything','Pow3R']:
 entry=meta[method];path=Path(entry['path'].replace('/workspace/data/','/mnt/data/r.khafizov/'))
 with path.open('rb') as f:
  header=[]
  while True:
   line=f.readline().decode().strip();header.append(line)
   if line=='end_header':break
  assert 'format ascii 1.0' in header
  points=np.loadtxt(f)
 points=points[np.isfinite(points[:,:3]).all(1)]
 idx=np.linspace(0,len(points)-1,min(len(points),65000),dtype=int);points=points[idx]
 mat=np.asarray(entry['final_object_matrix_world']);xyz=points[:,:3]@mat[:3,:3].T+mat[:3,3]
 xyz=xyz[:,[0,2,1]];xyz[:,2]*=-1
 clouds[method]={'positions':np.round(xyz,4).reshape(-1).tolist(),'colors':points[:,3:6].astype('uint8').reshape(-1).tolist()}
 sources[method]={'source':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'transform':entry['final_object_matrix_world'],'original_points':next(int(l.split()[-1]) for l in header if l.startswith('element vertex')),'displayed_points':len(points)}
output={'scene':'ScanNet · Sample 12','condition':'Strong camera-prior corruption','clouds':clouds,'sources':sources,'protocol':'Archived Robust3R second-pass output; archived MapAnything and Pow3R outputs. Existing similarity alignment and fixed transforms reused for display only. Deterministic evenly spaced point subsampling.'}
(ROOT/'static/data/experiments/comparison.json').write_text(json.dumps(output,separators=(',',':')))
print({k:v['displayed_points'] for k,v in sources.items()})
