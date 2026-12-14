import numpy as np
from scipy import ndimage as nd
from warp import warp, nuisance, correction
rng=np.random.default_rng(86)
x=(nd.gaussian_filter(rng.normal(size=(16,31,40)),1.5)*65+110).astype(np.float32); sp=(3,2,2)
assert np.array_equal(x,warp(x,np.zeros(x.shape+(3,)),sp))
m,delta=nuisance(x,sp); assert np.max(np.linalg.norm(delta,axis=-1))<=4
for mode in ('symmetric','one_sided','validated'):
 y,d,f=correction(x,m,sp,mode)
 assert y.shape==x.shape and d.shape==x.shape+(3,) and np.all(np.isfinite(d))
 assert np.max(np.linalg.norm(d,axis=-1))<=2.50001
 _,same,f0=correction(x,x,sp,mode)
 assert np.max(np.abs(same))==0 and f0==0
 print(mode,round(f,4))
print('PASS: identity, finite fields, cap, no deformation on identical frames')
