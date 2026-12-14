"""Known-geometry synthetic stress test of deformation only; no segmentation labels."""
import json
import numpy as np
from scipy import ndimage as ndi
from warp import nuisance,correction,warp
rng=np.random.default_rng(5813)
sp=(3.,2.,2.)
shape=(22,44,50)
z,y,x=np.indices(shape)
interior=(z>=4)&(z<shape[0]-4)&(y>=5)&(y<shape[1]-5)&(x>=5)&(x<shape[2]-5)
def invert(f):
 d=np.zeros_like(f)
 for _ in range(12):
  d=-np.stack([warp(f[...,j],d,sp) for j in range(3)],axis=-1)
 return d
res={}
for mag in (0.,0.3,0.8):
 rows=[]
 for scene in range(8):
  z0,y0,x0=rng.uniform(8,14),rng.uniform(12,30),rng.uniform(12,35)
  roi=((z-z0)/6)**2+((y-y0)/9)**2+((x-x0)/10)**2<1
  t=ndi.gaussian_filter(rng.normal(size=shape),1.4); t=t/np.std(t)
  pre=np.maximum(25,105+20*t+15*np.sin(x*.5)*np.cos(y*.15)).astype(np.float32)
  early=pre*(1+mag*roi)
  e,forward=nuisance(early,sp)
  inv=invert(forward)
  valid=interior&(e>0)
  def mae(d): return float(np.mean(np.linalg.norm(d-inv,axis=-1)[valid]))
  rr={'rigid_unchanged':mae(np.zeros_like(inv))}
  for mode in ('symmetric','one_sided','validated'):
   _,d,_=correction(pre,e,sp,mode)
   rr[mode]=mae(d)
  rows.append(rr)
 res[str(mag)]={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
print(json.dumps({'n_scenes_per_condition':8,'mean_residual_deformation_endpoint_error_mm':res},indent=2))
