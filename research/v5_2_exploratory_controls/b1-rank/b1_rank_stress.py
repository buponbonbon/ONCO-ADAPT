"""Prespecified actual digital tissue-vessel contrast test with known T1."""
import argparse, hashlib, json, re, zipfile
import numpy as np
from rank_b1 import evaluate_pair,slow_nominal
from qiba_b1 import SHA,frame

def run(path):
    with open(path,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==SHA
    coords=np.array([(x,y) for y in (15,25,35,45,55,65) for x in (5,15,25,35,45)]+[(42,75)])
    xy=coords[:,1],coords[:,0]
    E=np.exp(-5/np.array([1000.]*30+[1440.]))
    trunc=lambda q:np.stack((q[...,:30],np.repeat(q[...,30:],30,axis=-1)),axis=-1)
    ec=np.stack((E[:30],np.repeat(E[30],30)),axis=-1)
    esc=np.cos(np.deg2rad(25))
    factors=(.8,.9,1.1,1.2)
    frames=tuple(range(20,601,4))
    v=[]
    with zipfile.ZipFile(path) as z:
        files=[m for m in z.namelist() if m.startswith('B1_Correction_v13/') and '/DICOM_dyn/' in m and m.endswith('.dcm')]
        for factor0 in factors:
            pct=int(round(100*(factor0-1)))
            cfg=[m for m in files if f'_{pct:+d}Percent_' in m]
            pre=frame(z,cfg,1)[xy];assert (pre>0).all()
            v.append([frame(z,cfg,i)[xy]/pre for i in frames])
    raw=np.asarray(v)
    cs=np.cos(np.deg2rad(25)*np.asarray(factors))
    normalized=np.array([slow_nominal(r,E,1.,c,esc) for r,c in zip(raw,cs)])
    answer=[]
    for i,f in enumerate(factors):
        rp=trunc(raw[i])
        eb=np.broadcast_to(ec,rp.shape)
        cb=sorted(np.cos(np.deg2rad(25)*np.array([f-.01,f+.01])))
        # Known calibration regime ±1 percentage point; not optimized on outcome.
        sh,li,v=evaluate_pair(rp,eb,eb,(.995,1.005),cb,esc)
        # Reference reconstructed by separate SPGR inversion from three other encodings.
        # Conservative exclude consensus differences <0.003 (quantization scale).
        m=np.median(np.delete(normalized,i,axis=0),axis=0);p=trunc(m)
        d=p[...,0]-p[...,1]; keep=np.abs(d)>.003
        truth=np.sign(d); rawsg=np.sign(rp[...,0]-rp[...,1])
        def agg(x):
            cert=(x!=0)&keep
            return dict(certified=int(cert.sum()),wrong=int(((x!=truth)&cert).sum()),
                        correct_changes_vs_raw=int(((x==truth)&(x!=rawsg)&cert).sum()))
        answer.append(dict(scale=f,evaluable=int(keep.sum()),raw=agg(rawsg),joint=agg(sh),separate=agg(li)))
    return {'N_timepoints_per_angle':len(frames),'data_independent_objects':1,
            'reference':'Leave-angle-out SPGR-normalized consensus, no independent truth mask',
            'results':answer}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');a=p.parse_args(); print(json.dumps(run(a.archive),indent=2))
