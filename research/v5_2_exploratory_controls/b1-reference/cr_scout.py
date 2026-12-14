import numpy as np
rng=np.random.default_rng(717)
n=60000
# Mechanism stress panel, not fitted to subjects: four separated frames with distinct concentrations.
c=np.column_stack([np.zeros(n),rng.uniform(.1,.8,n),rng.uniform(.85,2.5,n),rng.uniform(.15,3.,n)])
tr=rng.uniform(.003,.009,n)
r1=rng.uniform(.5,1.4,n)
a=np.deg2rad(rng.uniform(8,22,n)); beta=rng.uniform(.55,1.45,n); g=rng.uniform(.75,1.25,n)
def signal(b,g):
    ca=np.cos(a*b)[:,None]
    st=-np.expm1(-tr[:,None]*(r1[:,None]+4.*c))
    return (g*np.sin(a*b))[:,None]*st/(1-ca+ca*st)
def cr(x):
    a,b,c,d=x.T
    return ((a-c)*(b-d))/((a-d)*(b-c))
truth=cr(np.exp(-tr[:,None]*4.*c)); raw=signal(beta,g); nominal=signal(np.ones(n),np.ones(n))
assert np.max(np.abs(cr(raw)-truth))<1e-9
Q=np.array([0,.0025,.005,.01,.02])
print('noise,median abs CR error, q90 abs CR error, coverage of distinct pair relative to noise')
for q in Q:
    z=raw*(1+q*rng.normal(size=raw.shape))
    e=np.abs(cr(z)-truth)
    denom=np.minimum(np.abs(z[:,0]-z[:,3]),np.abs(z[:,1]-z[:,2]))
    keep=denom>8*q*np.max(np.abs(z),axis=1)
    print(q, np.median(e),np.quantile(e,.9),np.mean(keep),np.quantile(e[keep],.9))
# Extra condition: the assumed frame-constant multiplicative gain is not automatic in acquisition.
raw_drift=raw*np.linspace(1,1.015,4)[None,:]
print('drift only median, q90',np.quantile(np.abs(cr(raw_drift)-truth),[.5,.9]))
