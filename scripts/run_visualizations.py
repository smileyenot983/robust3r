#!/usr/bin/env python3
"""Generate measured, one-pass Robust3R demonstrations in the existing Docker image.

Run from /workspace/cut3r with the repository and /workspace/data1 mounted.
Outputs are contained in this project page; input datasets are read-only.
"""
from pathlib import Path
import sys, json, hashlib, time, copy
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parent
sys.path[:0]=[str(REPO),str(REPO/'src')]
import numpy as np
import torch
from PIL import Image
from eval.benchmark.export_prefix_maps import MatchedFrame,load_sequence_batch
from eval.benchmark.launch import _ensure_blind3r_fields,_move_batch_to_device
from eval.benchmark.adapters import create_adapter
from eval.benchmark.blind3r_prior_scenarios import apply_scenario
from dust3r.inference import inference_precision_context
from dust3r.utils.camera import pose_encoding_to_camera

OUT=ROOT/'static/data/experiments'; OUT.mkdir(parents=True,exist_ok=True)
IMAGES=ROOT/'static/images/experiments'; IMAGES.mkdir(parents=True,exist_ok=True)
RAW=REPO/'eval_results/project_visualizations'; RAW.mkdir(parents=True,exist_ok=True)
WEIGHTS=REPO/'weights/checkpoint_v64_bcore1.pth'

def array(x):return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
def rgb(view):return np.clip((array(view['img'])[0].transpose(1,2,0)+1)*127.5,0,255).astype('uint8')
def absrel(pred,gt,mask):
 mask=mask & np.isfinite(gt)&(gt>0)
 return float(np.mean(np.abs(np.maximum(np.nan_to_num(pred,nan=0,posinf=0,neginf=0),1e-6)[mask]-gt[mask])/gt[mask]))
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def export_run(adapter,base,scenario,name):
 batch=copy.deepcopy(base)
 _ensure_blind3r_fields(batch)
 _move_batch_to_device(batch,torch.device('cuda'))
 apply_scenario(batch,scenario,seed=0)
 torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
 with torch.inference_mode(),inference_precision_context('tf32',torch.device('cuda')):
  result=adapter.predict(batch)
 torch.cuda.synchronize();elapsed=time.monotonic()-start
 records=[];clouds=[];depths=[];poses=[]
 for i,(view,pred) in enumerate(zip(batch,result.predictions)):
  gt=array(view['depthmap'])[0];valid=array(view['valid_mask'])[0].astype(bool)
  depth=array(pred['pts3d_in_self_view'])[0,...,2];depths.append(depth)
  points=array(pred['pts3d_in_other_view'])[0]
  colors=rgb(base[i]); conf=array(pred['conf'])[0]
  mask=np.isfinite(points).all(-1)&np.isfinite(conf)&(conf>1.5)&(np.linalg.norm(points,axis=-1)>1e-6)
  idx=np.flatnonzero(mask)
  if len(idx)>1800:idx=idx[np.linspace(0,len(idx)-1,1800,dtype=int)]
  clouds.append({'positions':np.round(points.reshape(-1,3)[idx],4).reshape(-1).tolist(),'colors':colors.reshape(-1,3)[idx].reshape(-1).tolist()})
  pose=pred['camera_pose']
  if pose.shape[-2:]!=(4,4):pose=pose_encoding_to_camera(pose)
  pose=array(pose)[0];poses.append(pose)
  record={'frame':i+1,'label':str(base[i]['label'][0]),'rgb_available':bool(view['img_mask'][0]),'abs_rel':absrel(depth,gt,valid),'camera':np.round(pose[:3,3],5).tolist()}
  records.append(record)
 np.savez_compressed(RAW/f'{name}.npz',predicted_depth=np.stack(depths),predicted_poses=np.stack(poses),ground_truth=np.stack([array(v['depthmap'])[0] for v in base]),valid_mask=np.stack([array(v['valid_mask'])[0] for v in base]))
 data={'scenario':scenario,'frames':records,'clouds':clouds,'elapsed_seconds':elapsed,'peak_reserved_gb':torch.cuda.max_memory_reserved()/1e9,'settings':adapter.model_settings(),'confidence_threshold':1.5,'points_per_frame_cap':1800,'depth_metric':'Native per-frame Abs Rel on GT-valid pixels; no fitted scale or shift','cloud_colors':'Original dataset RGB, including frames whose RGB was withheld from the model; display only.'}
 (OUT/f'{name}.json').write_text(json.dumps(data,separators=(',',':'),allow_nan=False))
 print(name,'AbsRel',np.mean([r['abs_rel'] for r in records]),'seconds',elapsed,flush=True)
 del batch,result;torch.cuda.empty_cache()
 return data,np.stack(depths)

def main():
 torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
 adapter=create_adapter('Blind3r',str(WEIGHTS),'cuda',model_update_type='state_afg_img_ttt3r',fast_inference=True,fully_recurrent=True,revisit=1)
 scene=Path('/workspace/data1/eval_cuter/seven_scenes/chess/seq-03')
 images=sorted(scene.glob('*.color.png'))
 selected=[images[i] for i in np.linspace(0,min(799,len(images)-1),40,dtype=int)]
 frames=[MatchedFrame(p.name.replace('.color.png',''),p,scene/p.name.replace('.color.png','.depth.proj.png'),scene/p.name.replace('.color.png','.pose.txt')) for p in selected]
 base=load_sequence_batch(frames,size=512,intrinsics=[525,525,320,240],seed=0)
 for i,v in enumerate(base):Image.fromarray(rgb(v)).save(IMAGES/f'recovery-{i+1:02d}.webp',quality=84)
 clean,_=export_run(adapter,base,'rgb_depth','recovery-clean')
 outage,_=export_run(adapter,base,'midskip','recovery-outage')
 recovery={'scene':'7Scenes · chess / seq-03','frame_count':40,'outage_frames':[11,30],'input_frames':[str(f.image_path) for f in frames],'clean':'recovery-clean.json','outage':'recovery-outage.json'}
 (OUT/'recovery.json').write_text(json.dumps(recovery,indent=2))
 provenance={'checkpoint':str(WEIGHTS.relative_to(REPO)),'checkpoint_sha256':sha(WEIGHTS),'script_sha256':sha(Path(__file__)),'model_settings':adapter.model_settings(),'precision':'tf32','size':512,'seed':0,'generated_at_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),'hardware':torch.cuda.get_device_name(0),'purpose':'Illustrative sequences, not benchmark averages.','recovery':recovery}
 (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2))
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
