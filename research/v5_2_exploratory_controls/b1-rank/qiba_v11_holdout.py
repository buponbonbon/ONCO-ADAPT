"""Held-out digital object version; injected nuisance on QIBA trajectories."""
import argparse,hashlib,io,json,zipfile
from itertools import combinations
import numpy as np
import pydicom
from rank_b1 import evaluate_pair,inflow,nominal_ratio

HASH='a15c7a612f828fe89525171e6766656427d8d279220bf929836268c7c6cb7e8b'
T=(200,500,2000,5000)
P=(180,240,360,600)
def run(path):
    with open(path,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==HASH
    xy=np.array([(y,x) for y in (15,25,35,45,55,65) for x in (5,15,25,35,45)]).T
    C=np.cos(np.deg2rad(30)); exposures=np.exp(-5/np.array(T))
    def frame(z,t,i):
        p=f'QIBA_v11_Tofts/QIBA_v11_Tofts_Siemens/T1_tissue_{t}/DICOM_dyn/QIBA_v11_Tofts_{i:04d}.dcm'
        a=pydicom.dcmread(io.BytesIO(z.read(p)));assert float(a.RepetitionTime)==5 and float(a.FlipAngle)==30
        return a.pixel_array[tuple(xy)].astype(float)
    with zipfile.ZipFile(path) as z:
        y=np.asarray([[frame(z,t,i)/frame(z,t,1) for i in P] for t in T])
    m,e=[],[]
    for i,j in combinations(range(len(T)),2):
        q1,q2=y[i],y[j]
        m.append(np.stack(np.broadcast_arrays(q1[:,:,None],q2[:,None,:]),axis=-1).reshape(-1,2))
        e.append(np.tile(exposures[[i,j]],(len(m[-1]),1)))
    setup={'all_T1_pairs':(np.concatenate(m),np.concatenate(e)), 'T1_500_vs_2000':(m[3],e[3])}
    out=[]
    for group,(rank_truth,E0) in setup.items():
        p=rank_truth*inflow(E0,C)
        E1=(1-p)/(1-C*p)
        d=rank_truth[:,0]-rank_truth[:,1]
        # This decision experiment ignores near quantization ties before injecting corruption.
        keep=np.abs(d)>.002
        for f in (.8,1.2):
            factor=np.deg2rad(30); c=np.cos(f*factor)
            raw=1.0005*inflow(E1,c)/inflow(E0,c)
            r=np.sign(raw[:,0]-raw[:,1]); truth=np.sign(d)
            for name,betabounds in [('no_B1_map',(.8,1.2)),('narrow_B1', (f-.005,f+.005))]:
                cb=tuple(sorted(np.cos(np.array(betabounds)*factor)))
                for terr in (0.,.04):
                    T0=-5/np.log(E0)
                    el=np.exp(-5/(T0*(1-terr)));eh=np.exp(-5/(T0*(1+terr)))
                    a,b,_=evaluate_pair(raw,el,eh,(.999,1.001),cb,C)
                    point=nominal_ratio(raw,E0,1.,np.mean(cb),C)
                    pt=np.sign(point[:,0]-point[:,1])
                    def stats(q):
                        use=(q!=0)&keep
                        return dict(certified=int(use.sum()),wrong=int((use&(q!=truth)).sum()),
                                    beneficial_reversals=int((use&(q==truth)&(q!=r)).sum()))
                    out.append(dict(group=group,n=int(keep.sum()),actual_B1=f,calibration=name,
                                    T1_MOE=terr,raw=stats(r),shared=stats(a),separate=stats(b),point_no_abstention=stats(pt)))
    return dict(sha256=HASH,frames=[1,*P],independent_objects=1,
                reference='UNDISTURBED nominal-angle ratios; nuisance injected after acquisition',results=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');a=p.parse_args();print(json.dumps(run(a.archive),indent=2))
