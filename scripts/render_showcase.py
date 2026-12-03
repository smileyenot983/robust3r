#!/usr/bin/env python3
"""Compose a clean RGB-D office showcase followed by views of the fixed final map."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];RAW=ROOT.parent/'eval_results/teaser_candidates/office_clean'
sys.path.insert(0,str(ROOT/'scripts'))
from render_teaser import render,font
from prepare_polished_teaser import view

OUT=RAW/'showcase_frames';MOBILE=RAW/'showcase_mobile_frames'

def display_camera(target,yaw=0,elevation=0):
 distance=(np.linalg.norm(target)+.8)*1.2
 start=-target/np.linalg.norm(target)*distance
 a=np.deg2rad(yaw);offset=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])@start
 offset[1]-=distance*np.sin(np.deg2rad(elevation));eye=target+offset
 forward=target-eye;forward/=np.linalg.norm(forward);right=np.cross(forward,[0,-1,0]);right/=np.linalg.norm(right);up=np.cross(right,forward)
 return eye,np.stack([right,-up,forward],axis=1),None,None

def compose():
 OUT.mkdir(exist_ok=True);MOBILE.mkdir(exist_ok=True)
 final=dict(np.load(RAW/'display/40.npz'));points=final['positions']
 # The bounding target is fixed from the completed map for all presentation frames.
 target=(np.quantile(points,.03,axis=0)+np.quantile(points,.97,axis=0))/2
 final_cam=display_camera(target)
 steps=[('build',i,0,0) for i in range(40) for _ in range(2)]
 steps += [('orbit',39,float(-32*np.sin(t*2*np.pi)),float(10*np.sin(t*np.pi)**2)) for t in np.linspace(0,1,96)]
 steps += [('orbit',39,0.,0.)]*12
 for index,(phase,i,yaw,elevation) in enumerate(steps):
  if (phase=='build' and index%2==1) or index>=176:
   __import__('shutil').copy2(OUT/f'{index-1:04d}.png',OUT/f'{index:04d}.png')
   __import__('shutil').copy2(MOBILE/f'{index-1:04d}.png',MOBILE/f'{index:04d}.png')
   continue
  if phase=='build':d=dict(np.load(RAW/'display'/f'{i+1:02d}.npz'));cam=final_cam
  else:d=final;cam=display_camera(target,yaw,elevation)
  reconstruction=render(d['positions'],d['colors'],cam,1240,760,point_radius=2)
  im=Image.new('RGB',(1600,1000),'white');draw=ImageDraw.Draw(im)
  draw.text((34,20),'Robust3R · RGB-D reconstruction',fill='#202a35',font=font(34,True))
  draw.text((34,75),'7Scenes office · 40 views · One causal pass · Camera priors withheld',fill='#526170',font=font(22))
  status=f'Building the scene · view {i+1} / 40' if phase=='build' else 'Final reconstruction · camera orbit'
  draw.text((310,132),status,fill='#214f9d',font=font(26,True))
  draw.text((34,134),'RGB input',fill='#202a35',font=font(23,True));im.paste(Image.open(RAW/f'rgb-{i:02d}.png').resize((240,180)),(34,177))
  draw.text((34,404),'Depth input',fill='#202a35',font=font(23,True));im.paste(Image.open(RAW/f'depth-{i:02d}.png').resize((240,180)),(34,447))
  draw.text((34,651),'Depth: 0–4 m',fill='#526170',font=font(19))
  draw.text((34,720),'RGB + depth',fill='#246436',font=font(22,True));draw.text((34,754),'on every view',fill='#526170',font=font(20))
  im.paste(reconstruction,(310,177))
  draw.text((34,959),'Observed RGB colors · Confidence-filtered point-cloud display · Illustrative playback timing',fill='#526170',font=font(18))
  im.save(OUT/f'{index:04d}.png')
  mobile=Image.new('RGB',(720,1260),'white');md=ImageDraw.Draw(mobile)
  md.text((24,20),'Robust3R · RGB-D reconstruction',fill='#202a35',font=font(29,True));md.text((24,73),'7Scenes office · 40 views · One causal pass',fill='#526170',font=font(21))
  md.text((24,129),'RGB input',fill='#202a35',font=font(23,True));md.text((370,129),'Depth input',fill='#202a35',font=font(23,True))
  mobile.paste(Image.open(RAW/f'rgb-{i:02d}.png').resize((300,225)),(24,166));mobile.paste(Image.open(RAW/f'depth-{i:02d}.png').resize((300,225)),(370,166))
  md.text((24,428),'Final map · camera orbit' if phase=='orbit' else f'Building the scene · view {i+1} / 40',fill='#214f9d',font=font(27,True))
  # Render the same viewpoint at a portrait-friendly viewport; do not stretch it.
  portrait=render(d['positions'],d['colors'],cam,672,680,point_radius=2)
  mobile.paste(portrait,(24,478));md.text((24,1197),'RGB + depth throughout · Camera priors withheld',fill='#526170',font=font(21))
  mobile.save(MOBILE/f'{index:04d}.png')
  if index in [79,104,151]:
   im.save(f'/tmp/robust3r-showcase-{index}.jpg')
   if index==104:
    im.save(ROOT/'static/images/experiments/showcase-teaser.webp',quality=93);mobile.save(ROOT/'static/images/experiments/showcase-teaser-mobile.webp',quality=93)
  if index%20==0:print('Rendered showcase frame',index,'/',len(steps),flush=True)
 provenance=json.loads((RAW/'provenance.json').read_text())
 provenance['run_name']='office_clean'
 provenance['scene']='7Scenes office / seq-01'
 provenance['purpose']='Clean RGB-D visual showcase, selected for clarity. This clip does not demonstrate RGB dropout.'
 provenance['display']={'point_radius_px':2,'confidence_threshold':2.5,'voxel_size_m':.008,'voxel_representative':'Highest-confidence observed-RGB prediction in each voxel; positions are retained predictions, not fitted or completed geometry.','colors':'Colors from RGB observations received by the model.','mesh_completion':False,'orbit_start_seconds':80/12,'orbit_duration_seconds':8,'video_frames':len(steps),'fps':12,'geometry_during_orbit':'Exactly the same completed point cloud throughout; only the camera changes.','yaw_range_degrees':[-32,32],'additional_elevation_degrees':[0,10],'render_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 (ROOT/'static/data/experiments/showcase-teaser.json').write_text(json.dumps(provenance,indent=2))
 # The interactive preview retains a deterministic subset of this same final map.
 idx=np.linspace(0,len(points)-1,min(len(points),300000),dtype=int);xyz=points[idx][:,[0,1,2]].copy();xyz[:,1:]*=-1
 data={'scene':provenance['scene'],'positions':np.round(xyz,4).reshape(-1).tolist(),'colors':final['colors'][idx].reshape(-1).tolist(),'source_points':len(points),'displayed_points':len(idx),'settings':provenance['settings'],'provenance':'showcase-teaser.json'}
 payload=json.dumps(data,separators=(',',':'),allow_nan=False)
 (ROOT/'static/data/experiments/showcase-final.json').write_text(payload)
 (ROOT/'static/data/experiments/showcase-final.js').write_text('window.robust3rExperiments=window.robust3rExperiments||{};window.robust3rExperiments["showcase-final"]='+payload+';')
 print('COMPLETE',len(steps),'frames',len(points),'final-map points',flush=True)
if __name__=='__main__':compose()
