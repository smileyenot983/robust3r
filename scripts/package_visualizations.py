#!/usr/bin/env python3
"""Package measured exports for HTTP and direct-file viewing after inference.

Run: python scripts/package_visualizations.py
The companion run_visualizations.py runs inside the existing CUT3R Docker image.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'static/data/experiments'
# These runs are error references, not browser geometry. Retain their full
# exports beside the raw inference arrays while keeping initial downloads small.
raw=ROOT.parent/'eval_results/project_visualizations'
raw.mkdir(parents=True,exist_ok=True)
for name in ['recovery-clean']:
 path=DATA/f'{name}.json'; payload=json.loads(path.read_text())
 if 'clouds' in payload:
  (raw/f'{name}-full.json').write_text(path.read_text())
  del payload['clouds']
  path.write_text(json.dumps(payload,separators=(',',':'),allow_nan=False))
for name in ['recovery-outage','recovery-clean','comparison']:
 payload=(DATA/f'{name}.json').read_text()
 (DATA/f'{name}.js').write_text('window.robust3rExperiments=window.robust3rExperiments||{};window.robust3rExperiments['+json.dumps(name)+']='+payload+';\n')
d=json.loads((DATA/'recovery-outage.json').read_text())
fig,ax=plt.subplots(figsize=(11,6),facecolor='#0e131a');ax.set_facecolor('#0e131a')
p=np.concatenate([np.array(c['positions']).reshape(-1,3) for c in d['clouds']]);colors=np.concatenate([np.tile([104,180,244],(len(c['positions'])//3,1)) if not d['frames'][i]['rgb_available'] else np.array(c['colors']).reshape(-1,3) for i,c in enumerate(d['clouds'])])/255
ax.scatter(p[:,0],-p[:,1],c=colors,s=.7,rasterized=True);ax.set_aspect('equal');ax.axis('off');fig.tight_layout(pad=0)
fig.savefig(ROOT/'static/images/experiments/recovery-poster.png',dpi=120,bbox_inches='tight',pad_inches=.05);plt.close(fig)
print('Packaged direct-file fallback data and measured poster.')
