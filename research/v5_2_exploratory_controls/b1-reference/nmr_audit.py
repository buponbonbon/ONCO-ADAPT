"""External phantom comparison using the exact five labeled vial anchors per array in Keenan Fig. 3."""
import sys, json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize_scalar
REF={'nicl2':{3:993,5:505,7:261,9:132,11:66}, 'mncl2':{3:1549,5:972,7:666,9:351,11:185}}
def signal(t,b,a,tr):
    z=np.deg2rad(b*a)
    e=np.exp(-tr/t)
    return np.sin(z)*(1-e)/(1-e*np.cos(z))
def fit_t(s,b,a,tr):
    def loss(l):
        h=signal(np.exp(l),b,a,tr)
        k=max(float(s@h/(h@h)),0)
        return float(np.square(s-k*h).sum())
    o=minimize_scalar(loss,bounds=(np.log(.025),np.log(5)),method='bounded',options={'xatol':1e-11})
    assert o.success
    return 1000*np.exp(o.x)
rows=[]
scans={}
for f in sorted(sys.argv[1:]):
    d=loadmat(f,simplify_cells=True)
    assert 'vial_masks_nicl2' in d and 'vial_masks_mncl2' in d
    a,tr=d['FitResults']['Protocol']['VFAData']['Mat'].T
    a,tr=a[-4:],tr[-4:]
    assert np.allclose(a,[5.4772,9.6549,17.019,30]) and np.allclose(tr,.023)
    assert d['D'].shape[-1]==7 and d['B1map'].shape==d['D'].shape[:3]
    scan=Path(f).stem.rsplit('MID',1)[1]
    for chem, refs in REF.items():
        masks=d['vial_masks_'+chem]>0
        assert masks.shape[-1]==14
        usable=np.isfinite(d['B1map'])&(d['B1map']>0)&np.isfinite(d['D'][...,-4:]).all(axis=-1)&(d['D'][...,-4:]>0).all(axis=-1)
        array_b=float(np.median(d['B1map'][np.any(masks,axis=-1)&usable]))
        t_pub=[]
        for vid,y in refs.items():
            m=masks[...,vid-1]&usable
            assert m.sum()>=25
            s=np.median(d['D'][m,-4:],axis=0)
            s=s/max(s)
            b=float(np.median(d['B1map'][m]))
            t_pub.append(float(np.nanmedian(d["FitResults"]["T1"][m])))
            predictions=[fit_t(s,x,a,tr) for x in [1.,array_b,b]]
            rows.append({'scan':scan,'array':chem,'vial':vid,'nmr':y,'b':b,'array_b':array_b,'ms':predictions,'ape': [100*abs(t/y-1) for t in predictions]})
        # corroborate published ROI vial ordering on the sampled anchors; do not sort or fit to refs
        if not np.all(np.diff(t_pub)<0): print("QC",scan,chem,t_pub,file=sys.stderr)
print(json.dumps(rows))
