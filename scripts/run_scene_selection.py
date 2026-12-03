#!/usr/bin/env python3
"""Export three real one-pass candidates for visual selection, preserving confidence/normals."""
from pathlib import Path
import sys,json,time,argparse
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parent
sys.path[:0]=[str(REPO),str(REPO/'src'),str(ROOT/'scripts')]
import numpy as np
import torch
from PIL import Image
from matplotlib import colormaps
from run_visualizations import array,rgb,absrel,sha
from eval.benchmark.data import DL3DV
from torch.utils.data._utils.collate import default_collate
from eval.benchmark.export_prefix_maps import MatchedFrame,load_sequence_batch
from eval.benchmark.launch import _ensure_blind3r_fields,_move_batch_to_device
from eval.benchmark.adapters import create_adapter
from eval.benchmark.blind3r_prior_scenarios import apply_scenario
from dust3r.inference import inference_precision_context

@torch.no_grad()
def main():
 torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
 showcase='--showcase' in sys.argv
 adapter=create_adapter('Blind3r',str(REPO/'weights/checkpoint_v64_bcore1.pth'),'cuda',model_update_type='cut3r' if showcase else 'state_afg_img_ttt3r',fast_inference=True,fully_recurrent=True,revisit=1)
 for name,seq in ([('office_clean','seq-01'),('courtyard','4')] if showcase else [('redkitchen','seq-03'),('office','seq-01'),('pumpkin','seq-03')]):
  out=REPO/'eval_results/teaser_candidates'/name;out.mkdir(parents=True,exist_ok=True)
  scene=Path('/workspace/data1/eval_cuter/seven_scenes')/name.replace('_clean','')/seq
  if name=='courtyard':
   dataset=DL3DV(ROOT='/workspace/data1/eval_cuter/dl3dv',split='test',resolution=(512,384),seed=42,frame_cutoff=300,seq_length=40)
   dataset._rng=np.random.default_rng(42);batch=list(default_collate([dataset[4]]));scene_label='DL3DV '+str(batch[0]['label'][0]).split('/')[0];frames=None
  else:
   files=sorted(scene.glob('*.color.png'));indices=np.linspace(0,len(files)-1,40,dtype=int)
   frames=[MatchedFrame(files[i].stem,files[i],scene/files[i].name.replace('.color.png','.depth.proj.png'),scene/files[i].name.replace('.color.png','.pose.txt')) for i in indices]
   batch=load_sequence_batch(frames,size=512,intrinsics=[525,525,320,240],seed=0);scene_label=f'7Scenes {name}/{seq}'
  sources=[str(v['instance'][0]) for v in batch];colors=[rgb(v) for v in batch]
  for i,v in enumerate(batch):
   Image.fromarray(colors[i]).save(out/f'rgb-{i:02d}.png')
   depth=array(v['depthmap'])[0];d=(colormaps['viridis'](np.clip(depth/4,0,1))[...,:3]*255).astype('uint8');d[depth<=0]=[30,35,43];Image.fromarray(d).save(out/f'depth-{i:02d}.png')
  _ensure_blind3r_fields(batch);_move_batch_to_device(batch,'cuda');apply_scenario(batch,'rgb_depth' if showcase else 'midskip',seed=0)
  torch.cuda.synchronize();start=time.monotonic()
  with inference_precision_context('tf32',torch.device('cuda')):output=adapter.predict(batch)
  torch.cuda.synchronize();elapsed=time.monotonic()-start;records=[]
  for i,(v,pred) in enumerate(zip(batch,output.predictions)):
   points=array(pred['pts3d_in_other_view'])[0];conf=array(pred['conf'])[0]
   dx=np.roll(points,-1,axis=1)-np.roll(points,1,axis=1);dy=np.roll(points,-1,axis=0)-np.roll(points,1,axis=0);normal=np.cross(dx,dy);normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-8)
   valid=np.isfinite(points).all(-1)&np.isfinite(conf)&(conf>1.5)&(np.linalg.norm(points,axis=-1)>1e-6)
   valid[1::2,:]=False;valid[:,1::2]=False
   np.savez_compressed(out/f'cloud-{i:02d}.npz',positions=points[valid],colors=colors[i][valid],normals=normal[valid],confidence=conf[valid],rgb_available=bool(v['img_mask'][0]))
   records.append({'selected_frame':i+1,'source':sources[i],'rgb_available':bool(v['img_mask'][0]),'points':int(valid.sum()),'depth_abs_rel':absrel(array(pred['pts3d_in_self_view'])[0,...,2],array(v['depthmap'])[0],array(v['valid_mask'])[0].astype(bool))})
  meta={'scene':scene_label,'frames':records,'selected_frames':40,'outage_frames':[] if showcase else [11,30],'size':512,'precision':'tf32','settings':adapter.model_settings(),'selection':'40 evenly spaced views across the recorded sequence (first 300 prepared views for DL3DV); scene selection is for visual quality, not benchmark ranking.','camera_priors':False,'depth_available':True,'gravity_in_first_camera':None,'checkpoint':'weights/checkpoint_v64_bcore1.pth','checkpoint_sha256':sha(REPO/'weights/checkpoint_v64_bcore1.pth'),'script_sha256':sha(Path(__file__)),'inference_seconds':elapsed}
  (out/'provenance.json').write_text(json.dumps(meta,indent=2));print(name,elapsed,'seconds','mean AbsRel',np.mean([r['depth_abs_rel'] for r in records]),flush=True)
  del output,batch,colors;torch.cuda.empty_cache()
if __name__=='__main__':main()
