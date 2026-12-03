#!/usr/bin/env python3
"""Depth-buffered point rendering and measured teaser composition; no invented geometry."""
from pathlib import Path
import json,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];RAW=ROOT.parent/'eval_results/teaser_bedroom'
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';BOLD='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
def font(n,bold=False):return ImageFont.truetype(BOLD if bold else FONT,n)
def load():
 clouds=[np.load(RAW/f'cloud-{i:02d}.npz') for i in range(40)]
 return [d['positions'] for d in clouds],[d['colors'].copy() for d in clouds]

def camera(points,offset):
 target=np.array([0.,-.25,3.]);eye=np.array(offset,dtype=float)
 forward=target-eye;forward/=np.linalg.norm(forward);right=np.cross(forward,[0,-1,0]);right/=np.linalg.norm(right);up=np.cross(right,forward)
 return eye,np.stack([right,-up,forward],axis=1),None,None

def render(points,colors,cam,width=620,height=550,highlight=None,point_radius=1,background=(235,238,241)):
 target,basis,center,extent=cam;q=(points-target)@basis
 scale=width/(2*np.tan(np.deg2rad(64)/2))
 xy=q[:,:2]/np.maximum(q[:,2:3],.1)*scale+[width/2,height/2];xy=np.rint(xy).astype(int)
 valid=(q[:,2]>.1)&(xy[:,0]>=0)&(xy[:,0]<width)&(xy[:,1]>=0)&(xy[:,1]<height)
 xy=xy[valid];z=q[valid,2];color=colors[valid]
 # Sort far to near and keep the nearest sample at each pixel.
 pixels=xy[:,1]*width+xy[:,0];order=np.lexsort((z,pixels));ordered=pixels[order]
 first=np.r_[True,ordered[1:]!=ordered[:-1]];idx=order[first]
 image=np.full((height*width,3),background,dtype='uint8');depth=np.full(height*width,np.inf)
 offsets=[(0,0),(1,0),(0,1),(-1,0),(0,-1)] if point_radius==1 else [(x,y) for y in range(-point_radius,point_radius+1) for x in range(-point_radius,point_radius+1) if x*x+y*y<=point_radius*point_radius]
 for dx,dy in offsets:
  x=xy[idx,0]+dx;y=xy[idx,1]+dy;ok=(x>=0)&(x<width)&(y>=0)&(y<height);j=idx[ok];pixel=y[ok]*width+x[ok];near=z[j]<depth[pixel];pixel=pixel[near];j=j[near];image[pixel]=color[j];depth[pixel]=z[j]
 return Image.fromarray(image.reshape(height,width,3))

def candidates():
 points,colors=load();p=np.concatenate(points);c=np.concatenate(colors)
 out=Image.new('RGB',(1800,1200),'white');draw=ImageDraw.Draw(out)
 for i,offset in enumerate([[0,0,-.5],[-.6,-.3,-1],[.6,-.3,-1],[0,-.8,-1],[-1,-.8,-1.5],[1,-.8,-1.5]]):
  image=render(p,c,camera(p,offset),600,550);x=i%3*600;y=i//3*600;out.paste(image,(x,y));draw.text((x+10,y+555),str(i)+' '+str(offset),fill='black',font=font(22))
 out.save('/tmp/robust3r-bedroom-views.jpg')

def compose():
 positions,colors=load();metadata=json.loads((RAW/'provenance.json').read_text())
 p=np.concatenate(positions);cam=camera(p,[0,-.3,-.8])
 OUT=RAW/'video_frames';OUT.mkdir(exist_ok=True)
 # Presentation frame rate is independent of model inference time.
 W,H=1600,930;steps=[(i,a) for i in range(40) for a in [0,.5,1]]+[(39,1)]*15
 for t,(frame,blend) in enumerate(steps):
  image=Image.new('RGB',(W,H),'white');draw=ImageDraw.Draw(image)
  draw.text((35,22),'RGB disappears. Reconstruction continues.',fill='#202a35',font=font(34,True))
  missing=10<=frame<30;status='RGB withheld' if missing else ('RGB restored' if frame>=30 else 'RGB available')
  draw.text((35,75),'ScanNet bedroom · One causal pass · Depth always available',fill='#526170',font=font(21))
  draw.rounded_rectangle((1235,27,1565,77),radius=12,fill='#dfedfc' if missing else '#e5f2e7');draw.text((1255,36),status,fill='#214f9d' if missing else '#246436',font=font(24,True))
  draw.text((35,128),'RGB input',fill='#202a35',font=font(22,True))
  if missing:
   draw.rectangle((35,166,275,346),fill='#1d2b3c');draw.text((61,227),'RGB withheld',fill='#a8d1ff',font=font(23,True))
  else:image.paste(Image.open(RAW/f'rgb-{frame:02d}.png').resize((240,180)),(35,166))
  draw.text((35,392),'Depth input',fill='#202a35',font=font(22,True));image.paste(Image.open(RAW/f'depth-{frame:02d}.png').resize((240,180)),(35,430))
  draw.text((35,632),'Depth: 0–5 m',fill='#526170',font=font(18))
  draw.text((310,128),'Robust3R',fill='#202a35',font=font(25,True));draw.text((955,128),'Reference map',fill='#202a35',font=font(25,True))
  active=[];pc=[]
  for i in range(frame+1):
   active.append(positions[i]);c=colors[i].copy()
   if 10<=i<30:
    c[:]=[188,192,198]
    if i==frame:c[:]=np.array([85,170,240])*(1-blend)+np.array([188,192,198])*blend
   pc.append(c)
  image.paste(render(np.concatenate(active),np.concatenate(pc),cam),(310,166))
  ref=min(frame,9);image.paste(render(np.concatenate(positions[:ref+1]),np.concatenate(colors[:ref+1]),cam),(955,166))
  draw.text((310,734),'New depth-only geometry briefly highlighted blue',fill='#526170',font=font(18))
  draw.text((955,734),'Held fixed after view 10; same run',fill='#526170',font=font(18))
  draw.text((35,796),f'Selected view {frame+1:02d} / 40',fill='#202a35',font=font(20,True))
  for i in range(40):
   x=310+i*31;color='#559ee5' if 10<=i<30 else '#6b9b77';color=color if i<=frame else '#e2e7ec';draw.rounded_rectangle((x,803,x+25,817),radius=2,fill=color)
  draw.text((310,838),'RGB + depth',fill='#526170',font=font(19));draw.text((620,838),'Depth only',fill='#214f9d',font=font(19,True));draw.text((1240,838),'RGB + depth',fill='#526170',font=font(19))
  draw.text((35,895),'Camera priors withheld · Fixed viewpoint · Illustrative playback timing · Depth-only geometry uses neutral colors',fill='#647180',font=font(17))
  image.save(OUT/f'{t:04d}.png')
  if t in [10,65,108]:image.save(f'/tmp/robust3r-teaser-review-{t}.jpg')
 print('Rendered',len(steps),'frames',flush=True)
 # A recognizable end-of-outage still is the static entry point.
 Image.open(OUT/'0089.png').save(ROOT/'static/images/experiments/bedroom-teaser.webp',quality=92)
 metadata['presentation']={'renderer':'Perspective projection with per-pixel depth buffering and 1-pixel cross splats','camera_eye':[0,-.3,-.8],'camera_target':[0,-.25,3],'horizontal_fov_degrees':64,'fixed_viewpoint':True,'frozen_reference_last_view':10,'video_frames':len(steps),'fps':12,'timing':'Illustrative playback; not inference speed','render_script_sha256':__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest()}
 (ROOT/'static/data/experiments/bedroom-teaser.json').write_text(json.dumps(metadata,indent=2))
def mobile():
 source=RAW/'video_frames';target=RAW/'mobile_frames';target.mkdir(exist_ok=True)
 for path in sorted(source.glob('*.png')):
  t=int(path.stem);frame=min(t//3,39);missing=10<=frame<30
  image=Image.new('RGB',(720,1450),'white');draw=ImageDraw.Draw(image)
  draw.text((24,20),'Reconstructing through RGB dropout',fill='#202a35',font=font(28,True))
  status='RGB withheld' if missing else ('RGB restored' if frame>=30 else 'RGB available')
  draw.text((24,73),status+' · Depth always available',fill='#214f9d' if missing else '#246436',font=font(23,True))
  draw.text((24,124),'RGB input',fill='#202a35',font=font(22,True));draw.text((370,124),'Depth input',fill='#202a35',font=font(22,True))
  original=Image.open(path)
  image.paste(original.crop((35,166,275,346)).resize((300,225)),(24,160));image.paste(original.crop((35,430,275,610)).resize((300,225)),(370,160))
  draw.text((24,421),'Robust3R · One causal pass',fill='#202a35',font=font(27,True))
  image.paste(original.crop((310,166,930,716)).resize((672,596)),(24,465))
  draw.text((24,1090),'Reference map',fill='#202a35',font=font(23,True));draw.text((24,1130),'Held at view 10',fill='#526170',font=font(21));draw.text((24,1165),'from this same run',fill='#526170',font=font(21))
  image.paste(original.crop((955,166,1575,716)).resize((300,266)),(396,1080))
  draw.text((24,1375),f'View {frame+1} / 40 · Blue briefly marks new depth-only geometry',fill='#526170',font=font(19))
  image.save(target/path.name)
 Image.open(target/'0089.png').save(ROOT/'static/images/experiments/bedroom-teaser-mobile.webp',quality=92)
 print('Rendered portrait version from the same measured frames.',flush=True)

if __name__=='__main__':
 if '--candidates' in sys.argv:candidates()
 elif '--mobile' in sys.argv:mobile()
 else:compose()
