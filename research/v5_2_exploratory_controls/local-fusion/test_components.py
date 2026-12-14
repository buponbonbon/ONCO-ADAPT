from itertools import product
import numpy as np
from components import _oracle, predict
rng=np.random.default_rng(7126)
for _ in range(1000):
 n=rng.integers(1,60,8); t=rng.integers(0,n+1); r=int(t.sum()+37)
 f=int(rng.integers(0,15)); z=22
 expected=max(2*(f+sum(t[i] for i,v in enumerate(s) if v))/(r+z+sum(n[i] for i,v in enumerate(s) if v)) for s in product((0,1),repeat=8))
 assert abs(expected-_oracle(t,n,r,f,z))<1e-12
for _ in range(10):
 x=rng.integers(0,2,(4,6,8,10)).astype(bool)
 p=rng.integers(100,180,x.shape[1:]); e=rng.integers(100,170,x.shape[1:])
 r,_,_=predict(x,p,e,(3,2,2))
 assert np.array_equal(r['local_rank'],predict(x,p,e*1.15,(3,2,2))[0]['local_rank'])
 for k in ('local_rank','local_vote'):
  assert (r[k]&~x.any(0)).sum()==0
  assert int((r[k]&~x[3]).sum())<=int(.25*x[3].sum())
  assert int((~r[k]&x[3]).sum())<=int(.25*x[3].sum())
print('PASS: 1000 exact-oracle enumerations and 10 fusion invariance / cap fixtures')
# Non-vacuous add and gain-invariance check with fixed valid support.
x=np.zeros((4,20,20,20),dtype=bool)
x[:,8:12,8:12,8:12]=True
x[:2,12:13,9:11,9:11]=True
pre=np.full(x.shape[1:],100.)
early=pre.copy()
early[12:13,9:11,9:11]=155.
a=predict(x,pre,early,(2,2,2))[0]['local_rank']
assert int((a&~x[3]).sum())==4
assert np.array_equal(a,predict(x,pre,early*1.28,(2,2,2))[0]['local_rank'])
print('PASS: nonempty, locally supported addition unchanged by safe uniform gain')
