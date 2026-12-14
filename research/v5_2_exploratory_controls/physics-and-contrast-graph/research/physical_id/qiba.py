"""Independent digital-reference input, stressed synthetically; no patient MRI."""
import argparse, hashlib, io, json, zipfile
from itertools import combinations
import numpy as np
import pydicom
from interval import identified,identified_poly

SHA='efec973e12cb78f2bb1424fe730cbe81410005c6cb4e895bc7d5a2c0ef2a5df8'
def volume(archive,frame):
    prefix='QIBA_v10_Tofts/QIBA_v10_Tofts_Siemens/DICOM_dyn/QIBA_DYN_v10_beta1_'
    with zipfile.ZipFile(archive) as z:
        matches=[m for m in z.namelist() if m.startswith(prefix+f'{frame:03d}.dcm')]
        assert len(matches)==1,(frame,len(matches))
        ds=pydicom.dcmread(io.BytesIO(z.read(matches[0])))
    x=ds.pixel_array.astype(float)
    return x*float(getattr(ds,'RescaleSlope',1.))+float(getattr(ds,'RescaleIntercept',0.))

def affine_consensus(x,y,t,k,r):
    a=np.column_stack((np.ones(len(x)),x)); q=np.r_[1.,t]
    best=None
    for ids in combinations(range(len(x)),3):
        b=a[list(ids)]
        if abs(np.linalg.det(b))<1e-9:continue
        coef=np.linalg.solve(b,y[list(ids)])
        e=np.abs(a@coef-y)
        mask=e<=2*r+1e-12
        score=(int(mask.sum()),-float(np.sort(e)[:len(x)-k].sum()))
        if best is None or score>best[0]:best=(score,coef,mask)
    _,c,mask=best
    if mask.sum()>=3:c=np.linalg.lstsq(a[mask],y[mask],rcond=None)[0]
    return float(q@c)

def run(path):
    with open(path,'rb') as fd:assert hashlib.file_digest(fd,'sha256').hexdigest()==SHA
    a=volume(path,1)
    xy=np.array([(x,y) for x in (28,33,37,42,47) for y in (2,5,7)])
    tg=np.array([(x,y) for y in (15,25,35,45,55,65) for x in (5,15,25,35,45)])
    # A fixed sampled subset of the grid reduces runtime without case selection.
    tg=tg[np.arange(0,30,2)]
    A=xy/[49.,79.];T=tg/[49.,79.]
    assert a.ndim==2 and a.shape[0]>=80 and a.shape[1]>=50
    rng=np.random.default_rng(465007)
    results={}
    for regime in ('affine','nonlinear'):
        rows=[]
        for frame in (120,240,480):
            post=volume(path,frame)
            def ratios(z):
                x,y=z.T;assert np.all((a[y,x]>0)&(post[y,x]>0))
                return np.log(post[y,x]/a[y,x])
            anchors=ratios(xy)
            assert abs(anchors).max()<.01, 'documented nonenhancing strip is not invariant at fixed pixels'
            truth=ratios(tg)
            for _ in range(12):
                g=rng.uniform(-.45,.45);d=rng.normal(size=2);d/=np.linalg.norm(d)
                phase=rng.uniform(0,2*np.pi)
                def field(x):return g+.24*(x@d)+(.034*np.sin(2*np.pi*x[...,1]+phase) if regime=='nonlinear' else 0.)
                ra=.016;L=.46;k=3
                yy=anchors+field(A)+rng.uniform(-.005,.005,len(A))
                idx=rng.choice(len(A),k,replace=False)
                yy[idx]+=rng.choice([-1,1],size=k)*rng.uniform(.11,.55,k)
                for t,h in zip(T,truth):
                    obs=h+field(t)
                    b=identified_poly(yy,ra,A,t,obs,L,k)
                    w=identified(yy,ra,A,t,obs,L,k,pairwise=False)
                    assert b and w
                    mid=lambda a:(a[0][0]+a[-1][1])/2
                    rows.append([any(lo-1e-8<=h<=hi+1e-8 for lo,hi in b),
                        b[-1][1]-b[0][0],w[-1][1]-w[0][0],
                        abs(mid(b)-h),abs(mid(w)-h),abs(obs-np.median(yy)-h),
                        abs(obs-np.quantile(yy,.15)-h),
                        abs(obs-affine_consensus(A,yy,t,k,ra)-h)])
        keys=['truth_containment','width_joint','width_individual_only','mae_joint','mae_individual_only','mae_median','mae_p15','mae_affine_consensus']
        results[regime]=dict(N=len(rows),**dict(zip(keys,np.mean(rows,axis=0).tolist())))
    return {'archive':SHA,'frames':[1,120,240,480],'results':results,
            'independent_units':'One open digital object; frames/patches/stress draws not patients.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');a=p.parse_args();print(json.dumps(run(a.archive),indent=2))
