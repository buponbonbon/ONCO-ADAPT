"""Artifact recovery check; first two eligible complete early pairs from public AMBL archive, no tuning."""
import gzip, hashlib, io, json, tarfile, time
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import yaml
from scripts.run_v5_dev_correction_benchmark import V5CandidatePipeline
from scripts.run_v5_2_g6_fresh_holdout_ambl import _build_ambl_alias_map, _match_ambl_pid, _extract_phase_idx, _canonical_resize_trilinear
from onco_adapt.imaging.phase_correction_v5 import apply_perturbation_v5
from onco_adapt.evaluation.paired_action_metrics_v5 import inverse_resample_mask_nearest_v5
p=Path('/tmp/onco-replay')
torch.set_num_threads(4)
def nii(b):
 b=gzip.decompress(b) if b.startswith(b'\x1f\x8b') else b
 fh=nib.FileHolder(fileobj=io.BytesIO(b))
 return nib.Nifti1Image.from_file_map({'image':fh,'header':fh})
def select():
 meta=pd.read_csv(p/'BreastDCEDL_AMBL_paitents.csv')
 aliases=_build_ambl_alias_map(meta[meta.n_tum>=1])
 out={}; tmp={}
 with tarfile.open(p/'prefix.tgz','r|gz') as t:
  try:
   for m in t:
    k=_match_ambl_pid(m.name,aliases); i=_extract_phase_idx(m.name)
    if not m.isfile() or k is None or k in out or i not in (0,1): continue
    v=tmp.setdefault(k,{})
    v[i]=t.extractfile(m).read()
    if len(v)==2:
     out[k]=tmp.pop(k)
     if len(out)==2: break
  except (tarfile.ReadError,EOFError):
   pass
 if not out: raise ValueError('No complete eligible pair in prefix')
 return out,aliases
out,aliases=select()
print('complete eligible pairs',len(out),flush=True)
pipe=V5CandidatePipeline(Path.cwd(),torch.device('cpu'))
cc=yaml.safe_load(Path('configs/prospective_protocol_v5_2.yaml').read_text())['perturbation_schedule']['primary_locked_stress_6']
preds={}; geo={}; t0=time.monotonic()
for k,v in out.items():
 i0,i1=nii(v[0]),nii(v[1]); del v
 assert i0.shape==i1.shape and np.max(np.abs(i0.affine-i1.affine))<=1e-3
 tran=i0.shape[2]<=min(i0.shape[0],i0.shape[1]); flip=tran and nib.aff2axcodes(i0.affine)[1]=='A'
 native_shape=i0.shape[::-1] if tran else i0.shape
 spacing=i0.header.get_zooms()[::-1] if tran else i0.header.get_zooms()
 sp=tuple(float(a*b/c) for a,b,c in zip(spacing,native_shape,(48,128,128)))
 def canon(img):
  a=np.asarray(img.dataobj,dtype=np.float32)
  if tran: a=a.transpose(2,1,0)
  if flip: a=a[:,::-1,:]
  return _canonical_resize_trilinear(a)
 pr,ea=canon(i0),canon(i1)
 geo[k]=(i0.shape,i0.affine,tran,flip)
 del i0,i1
 preds[k]={}
 for cond in (None,cc[0]):
  x=apply_perturbation_v5(pr,ea,sp,cond,k,device=pipe.device) if cond else {'pre_pert':pr,'early_pert':ea}
  cid=cond['id'] if cond else 'clean'
  r=pipe.run_single_scan_condition(x['pre_pert'],x['early_pert'],sp,include_baselines=True,include_tta36=False,include_b1_b2=False)
  preds[k][cid]={ak:r['masks_canon'][ak] for ak in ('0_identity','RG_seq')}
  print(cid,'predictions done',round(time.monotonic()-t0,1),flush=True)
digest=hashlib.sha256()
for v in preds.values():
 for a in v.values():
  for m in a.values(): digest.update(m.tobytes())
ref={}
with tarfile.open(p/'sus_tum.tar.gz','r|gz') as t:
 for m in t:
  bn=Path(m.name).name.lower()
  if not m.isfile() or '_bng' in bn or 'benign' in bn or not bn.endswith(('.nii','.nii.gz')): continue
  if '_tum' not in bn and '/tum/' not in f'/{m.name.lower()}/': continue
  k=_match_ambl_pid(m.name,aliases)
  if k not in preds: continue
  shp,aff,tran,flip=geo[k]
  im=nii(t.extractfile(m).read())
  assert shp==im.shape and np.max(np.abs(aff-im.affine))<=1e-3
  a=np.asarray(im.dataobj)>0.5
  if tran: a=a.transpose(2,1,0)
  ref[k]=a|ref[k] if k in ref else a
scores={}
for k,v in preds.items():
 if k not in ref or not ref[k].any(): continue
 for cid,a in v.items():
  for ak,m in a.items():
   if geo[k][-1]: m=m[:,::-1,:].copy()
   r=ref[k]
   pred=inverse_resample_mask_nearest_v5(m,r.shape)
   s=2*int(np.count_nonzero(pred&r))/(int(np.count_nonzero(pred))+int(np.count_nonzero(r)))
   scores.setdefault(cid,{}).setdefault(ak,[]).append(s)
summary={'scope':'public previously used AMBL, first two available malignant early pairs, native-grid Dice, CPU, not full V5.2 policy or validation','inferred_cases':len(preds),'scored_cases':sum(bool(k in ref and ref[k].any()) for k in preds),'prediction_sha256_before_scoring':digest.hexdigest(),'means':{c:{a:float(np.mean(v)) for a,v in s.items()} for c,s in scores.items()},'elapsed_s':time.monotonic()-t0}
(p/'replay.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary),flush=True)
