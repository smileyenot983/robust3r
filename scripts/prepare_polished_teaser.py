#!/usr/bin/env python3
"""Prepare display clouds from actual predictions; no mesh completion or GT geometry."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];RAW=ROOT.parent/'eval_results/teaser_candidates'
sys.path.insert(0,str(ROOT/'scripts'))
from render_teaser import render,font

def load(name):
 return [dict(np.load(RAW/name/f'cloud-{i:02d}.npz')) for i in range(40)]

def fuse(clouds,end):
 p=np.concatenate([c['positions'] for c in clouds[:end]]);c=np.concatenate([c['colors'] for c in clouds[:end]]);n=np.concatenate([c['normals'] for c in clouds[:end]]);conf=np.concatenate([c['confidence'] for c in clouds[:end]])
 observed=np.concatenate([np.full(len(c['positions']),bool(c.get('rgb_available',not(10<=i<30)))) for i,c in enumerate(clouds[:end])])
 # One representative prediction per voxel. Prefer an actual RGB observation
 # within a voxel; retain its position instead of moving/smoothing geometry.
 valid=np.isfinite(p).all(1)&np.isfinite(n).all(1)&(conf>=2.5);p,c,n,conf,observed=[a[valid] for a in [p,c,n,conf,observed]]
 vox=np.floor(p/.008).astype('int64');vox-=vox.min(0);shape=vox.max(0)+1;keys=(vox[:,0]*shape[1]+vox[:,1])*shape[2]+vox[:,2]
 order=np.lexsort((-conf,-observed.astype('int8'),keys));sortedkeys=keys[order];keep=order[np.r_[True,sortedkeys[1:]!=sortedkeys[:-1]]]
 p,c,n,observed=[a[keep] for a in [p,c,n,observed]];c=c.copy();unknown=~observed
 # Appearance transfer is bounded to 3 cm and uses received RGB only, from the
 # current prefix. It cannot change a predicted 3D position or access future RGB.
 colored=observed.copy()
 if np.any(unknown) and np.any(observed):
  source=cKDTree(p[observed]);distance,index=source.query(p[unknown],workers=4,distance_upper_bound=.03)
  matching=distance<.03;dest=np.flatnonzero(unknown)[matching];src=np.flatnonzero(observed)[index[matching]]
  normal_ok=np.abs(np.sum(n[dest]*n[src],axis=1))>.7;dest=dest[normal_ok];src=src[normal_ok]
  c[dest]=c[src];colored[dest]=True
 shade=.55+.45*np.abs(n@np.array([.3,-.7,-.64]));c[~colored]=(np.array([190,198,207])[None,:]*shade[~colored,None]).astype('uint8')
 return {'positions':p,'colors':c,'normals':n,'colored':colored}

def view(points,yaw=0,elevation=0):
 target=(np.quantile(points,.03,axis=0)+np.quantile(points,.97,axis=0))/2
 start=-target;distance=np.linalg.norm(start)+.8
 # Rotate a camera around the scene; geometry remains fixed throughout.
 start=start/np.linalg.norm(start)*distance
 a=np.deg2rad(yaw);b=np.deg2rad(elevation)
 rot=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
 offset=rot@start;offset[1]-=distance*np.sin(b)
 eye=target+offset;forward=target-eye;forward/=np.linalg.norm(forward);right=np.cross(forward,[0,-1,0]);right/=np.linalg.norm(right);up=np.cross(right,forward)
 return eye,np.stack([right,-up,forward],axis=1),None,None

def candidates():
 sheet=Image.new('RGB',(1800,1530),'white');draw=ImageDraw.Draw(sheet)
 for row,name in enumerate((['office_clean','courtyard'] if '--showcase' in sys.argv else ['redkitchen','office','pumpkin'])):
  clouds=load(name);d=fuse(clouds,40);np.savez_compressed(RAW/name/'final-display.npz',**d)
  for col,yaw in enumerate([-25,0,25]):
   im=render(d['positions'],d['colors'],view(d['positions'],yaw),600,460);sheet.paste(im,(col*600,row*510));draw.text((col*600+10,row*510+465),name+f' / {yaw} degrees',fill='#202a35',font=font(23,True))
  print(name,len(d['positions']),'display points',f'{d["colored"].mean():.1%}','observed color coverage',flush=True)
 sheet.save('/tmp/robust3r-polished-scene-review.jpg')

def prepare(name):
 clouds=load(name);out=RAW/name/'display';out.mkdir(exist_ok=True)
 for end in range(1,41):
  d=fuse(clouds,end);np.savez_compressed(out/f'{end:02d}.npz',**d)
  if end%10==0:print(name,'prepared prefix',end,flush=True)

if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]!='--showcase':prepare(sys.argv[1])
 else:candidates()
