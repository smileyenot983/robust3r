#!/usr/bin/env python3
"""Run a dense, causal ScanNet teaser export in the existing CUT3R image."""
from pathlib import Path
import sys,copy,json,time,hashlib
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parent
sys.path[:0]=[str(REPO),str(REPO/'src'),str(ROOT/'scripts')]
import numpy as np
import torch
from PIL import Image
from matplotlib import colormaps
from run_visualizations import array,rgb,absrel,sha
from eval.benchmark.export_prefix_maps import MatchedFrame,load_sequence_batch
from eval.benchmark.launch import _ensure_blind3r_fields,_move_batch_to_device
from eval.benchmark.adapters import create_adapter
from eval.benchmark.blind3r_prior_scenarios import apply_scenario
from dust3r.inference import inference_precision_context

OUT=REPO/'eval_results/teaser_bedroom';OUT.mkdir(parents=True,exist_ok=True)
@torch.no_grad()
def main():
 torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
 scene=Path('/workspace/data1/scans_test_prepared/scene0734_00');files=sorted((scene/'color_90').glob('*.jpg'))
 indices=np.linspace(0,len(files)-1,40,dtype=int)
 frames=[MatchedFrame(files[i].stem,files[i],scene/'depth_90'/f'{files[i].stem}.png',scene/'pose_90'/f'{files[i].stem}.txt') for i in indices]
 batch=load_sequence_batch(frames,size=512,intrinsics=[578,578,319,243],seed=0)
 colors=[rgb(v) for v in batch]
 # Save the input depth on a fixed physical scale.
 for i,v in enumerate(batch):
  Image.fromarray(colors[i]).save(OUT/f'rgb-{i:02d}.png')
  depth=array(v['depthmap'])[0];d=(colormaps['viridis'](np.clip(depth/5,0,1))[...,:3]*255).astype('uint8');d[depth<=0]=[30,35,43];Image.fromarray(d).save(OUT/f'depth-{i:02d}.png')
 _ensure_blind3r_fields(batch);_move_batch_to_device(batch,'cuda');apply_scenario(batch,'midskip',seed=0)
 adapter=create_adapter('Blind3r',str(REPO/'weights/checkpoint_v64_bcore1.pth'),'cuda',model_update_type='state_afg_img_ttt3r',fast_inference=True,fully_recurrent=True,revisit=1)
 torch.cuda.synchronize();start=time.monotonic()
 with inference_precision_context('tf32',torch.device('cuda')):output=adapter.predict(batch)
 torch.cuda.synchronize();elapsed=time.monotonic()-start
 records=[]
 for i,(v,pred) in enumerate(zip(batch,output.predictions)):
  points=array(pred['pts3d_in_other_view'])[0];conf=array(pred['conf'])[0]
  valid=np.isfinite(points).all(-1)&np.isfinite(conf)&(conf>1.5)&(np.linalg.norm(points,axis=-1)>1e-6)
  # Retain dense samples on a regular pixel grid, with matched source colors.
  valid[1::2,:]=False;valid[:,1::2]=False
  xyz=points[valid];color=colors[i][valid]
  np.savez_compressed(OUT/f'cloud-{i:02d}.npz',positions=xyz,colors=color)
  record={'selected_frame':i+1,'source_frame':files[indices[i]].name,'rgb_available':bool(v['img_mask'][0]),'points':len(xyz),'depth_abs_rel':absrel(array(pred['pts3d_in_self_view'])[0,...,2],array(v['depthmap'])[0],array(v['valid_mask'])[0].astype(bool))}
  records.append(record)
 metadata={'scene':'ScanNet scene0734_00','selected_frames':40,'selection':'40 evenly spaced views from the 90 prepared views, in recorded order. Scene chosen for visual readability.','outage_frames':[11,30],'depth':'Available on every selected frame. Camera priors withheld.','settings':adapter.model_settings(),'size':512,'precision':'tf32','checkpoint':'weights/checkpoint_v64_bcore1.pth','checkpoint_sha256':sha(REPO/'weights/checkpoint_v64_bcore1.pth'),'script_sha256':sha(Path(__file__)),'inference_seconds':elapsed,'hardware':torch.cuda.get_device_name(0),'frames':records,'reference':'Frozen copy of this same run at selected frame 10, for visualizing map growth. Not a competing method.','colors':'RGB-observed points use input colors. Depth-only points are rendered neutral gray, with newly added points briefly highlighted blue. Withheld RGB is not used to color the displayed reconstruction.'}
 (OUT/'provenance.json').write_text(json.dumps(metadata,indent=2));print('COMPLETE',elapsed,'seconds',sum(r['points'] for r in records),'points',flush=True)
if __name__=='__main__':main()
