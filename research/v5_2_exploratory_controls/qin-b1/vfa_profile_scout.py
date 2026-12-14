"""Conditional VFA identifiability diagnostic, not a B1/T1 calibration."""
import argparse, io, zipfile, json
from collections import defaultdict
import numpy as np
import pydicom

def arrays(path):
    rows=defaultdict(dict);tr=set()
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if not n.endswith('.dcm'):continue
            d=pydicom.dcmread(io.BytesIO(z.read(n)))
            k=int(d.TemporalPositionIdentifier)
            p=tuple(round(float(x),3) for x in d.ImagePositionPatient)
            if p in rows[k]:raise ValueError('duplicate volumes')
            if d.RescaleType!='normalized':raise ValueError('requires consistent VFA display scaling')
            rows[k][p]=d.pixel_array.astype(float)*float(d.RescaleSlope)+float(d.RescaleIntercept)
            tr.add(float(d.RepetitionTime))
    ts=sorted(rows)
    if tuple(ts)!=tuple(range(1,11)) or len(tr)!=1:raise ValueError('expected ten temporal positions')
    keys=sorted(rows[ts[0]])
    if any(set(rows[t])!=set(keys) for t in ts):raise ValueError('invalid geometry')
    return np.asarray([[rows[t][k] for k in keys] for t in ts]),tr.pop()

def run(path):
    a,tr=arrays(path)
    # Fixed patches on all slices; top 40% baseline-supported patches, not tissue labels.
    _,S,H,W=a.shape
    arr=a[:,:,:H//16*16,:W//16*16].reshape(10,S,H//16,16,W//16,16)
    p=np.moveaxis(np.median(arr,axis=(3,5)),0,-1).reshape(-1,10)
    support=(p[:,0]>0)&(p[:,-1]>0)&(np.mean(p,axis=1)>=np.quantile(np.mean(p,axis=1),.60))
    y=p[support];y=y/np.linalg.norm(y,axis=1,keepdims=True)
    B=np.linspace(.65,1.35,141);T=np.geomspace(250.,2500.,180)
    rr={}
    for name,A in {'published_angles_descending_hypothesis':np.arange(20.,0.,-2.),
                   'ascending_negative_control':np.arange(2.,21.,2.)}.items():
        E=np.exp(-tr/T)[None,:,None]
        A1=np.deg2rad(A)[None,None,:]*B[:,None,None]
        X=np.sin(A1)*(1-E)/(1-np.cos(A1)*E)
        X=X/np.linalg.norm(X,axis=2,keepdims=True)
        sim=X.reshape(-1,10)@y.T
        err=np.sqrt(np.clip(1-sim**2,0,1)).reshape(len(B),len(T),len(y))
        prof=err.min(axis=1)
        i=prof.argmin(axis=0); lo=prof[i,np.arange(len(y))]
        def widths(extra):
            ok=prof<=lo+extra
            l=np.argmax(ok,axis=0);r=len(B)-1-np.argmax(ok[::-1],axis=0)
            return dict(p10_p50_p90=list(map(float,np.quantile(B[r]-B[l],[.1,.5,.9]))),
                        fraction_boundary=float(((l==0)|(r==len(B)-1)).mean()),
                        proportion_width_less_0_02=float((B[r]-B[l]<.02000001).mean()))
        rr[name]=dict(n_patches=len(y),error_min_p10_p50_p90=list(map(float,np.quantile(lo,[.1,.5,.9]))),
                      profile_width_at_relative_residual_plus005=widths(.005),
                      profile_width_at_relative_residual_plus010=widths(.010))
    return {'single_study_only':True,'candidate_B1_factor_limits':[.65,1.35],
            'fit_T1_limits_ms':[250,2500],'interpretation':'width sensitivity, not a confidence interval or true B1/T1',
            'results':rr}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('vfa_zip');a=p.parse_args()
    print(json.dumps(run(a.vfa_zip),indent=2))
