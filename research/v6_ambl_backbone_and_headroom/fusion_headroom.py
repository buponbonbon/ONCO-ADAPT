"""GT-only diagnostic, not a deployable fusion method."""
import argparse, hashlib, json, tarfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import label
from audit import mask_coords
G=(48,128,128)
DIGEST='d9a6a51246b433ebe7505307d20da172b49e1d87b9151cfd856de7905f1fb31b'
def oracle(t,w,p,v,total):
    t,w=np.asarray(t),np.asarray(w); ok=w>0; t,w=t[ok],w[ok]
    ix=np.argsort(-t/w,kind='stable')
    return float(np.max(2*np.r_[p,p+np.cumsum(t[ix])]/(total+np.r_[v,v+np.cumsum(w[ix])])))
def test():
    rng=np.random.default_rng(6001)
    for _ in range(2000):
        n=int(rng.integers(0,9)); w=rng.integers(1,20,n); t=rng.integers(0,w+1)
        v=int(rng.integers(0,20)); p=int(rng.integers(0,v+1)); total=max(1,p+int(t.sum())+int(rng.integers(0,30)))
        bits=((np.arange(1<<n)[:,None]>>np.arange(n))&1)
        brute=np.max(2*(p+bits@t)/(total+v+bits@w))
        assert abs(oracle(t,w,p,v,total)-brute)<1e-12
    return 2000
def pair(lo,hi,coords,shape):
    maps=[(np.arange(n)*g/n).astype(int) for n,g in zip(shape,G)]
    c=[np.bincount(m,minlength=g) for m,g in zip(maps,G)]
    w=c[0][:,None,None]*c[1][None,:,None]*c[2][None,None,:]
    t=np.zeros(G,dtype=np.int64); np.add.at(t,tuple(m[x] for m,x in zip(maps,coords)),1)
    total=int(t.sum()); assert total>0 and np.all(t<=w)
    fixed=lo&hi; union=lo|hi; opt=lo^hi; p=int(t[fixed].sum()); v=int(w[fixed].sum())
    tg,wg=[],[]
    for side in (lo&~hi,hi&~lo):
        lab,n=label(side)
        tg.extend(np.bincount(lab.ravel(),weights=t.ravel(),minlength=n+1)[1:]); wg.extend(np.bincount(lab.ravel(),weights=w.ravel(),minlength=n+1)[1:])
    comp=oracle(tg,wg,p,v,total); cell=oracle(t[opt],w[opt],p,v,total)
    l,h,i,u=[float(2*t[m].sum()/(total+w[m].sum())) for m in (lo,hi,fixed,union)]
    assert comp+1e-12>=max(l,h,i,u) and cell+1e-12>=comp
    return [l,h,i,u,max(l,h),comp,cell,float(t[union].sum()/total)]
def main():
    p=argparse.ArgumentParser()
    for k in ('cache','metadata','masks','out'): p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args(); tests=test(); meta=pd.read_csv(a.metadata); ids=sorted(meta.loc[meta.n_tum>=1,'pid']); assert len(ids)==63
    assert hashlib.md5(a.masks.read_bytes()).hexdigest()=='14d77cdc88cb702ff5f46fdc94a9a291'
    sha=hashlib.sha256()
    for j in range(63):
        with np.load(a.cache/f'{j:02d}.npz',allow_pickle=False) as d:
            sha.update(np.array(d['priority'],dtype='<f8').tobytes()); sha.update(d['masks'].tobytes())
    assert sha.hexdigest()==DIGEST
    rows=[]
    with tarfile.open(a.masks) as tar:
        for j,pid in enumerate(ids):
            with np.load(a.cache/f'{j:02d}.npz',allow_pickle=False) as d:
                ns=tuple(d['ns']); aff=d['aff']; lo,hi=[np.unpackbits(m).reshape(G).astype(bool) for m in d['masks']]
            shape,coords,ma,_=mask_coords(tar.extractfile('sus_tum/'+pid+'_tum.nii.gz').read()); assert shape==ns and np.allclose(aff,ma)
            rows.append(pair(lo,hi,coords,shape))
    s=np.asarray(rows); keys=['low','high','intersection','union','whole_mask_oracle','component_oracle','cell_oracle','union_truth_recall']
    result={'status':'EXPLORATORY_GT_ORACLE_ONLY','n':63,'synthetic_exhaustive_checks':tests,'prediction_sha256':sha.hexdigest(),'means':dict(zip(keys,map(float,s.mean(0)))),'gains_vs_high':{k:float((s[:,j]-s[:,1]).mean()) for j,k in enumerate(keys[2:7],2)},'component_gain_over_high_ge_0.02':int(((s[:,5]-s[:,1])>=.02).sum()),'cell_gain_over_high_ge_0.02':int(((s[:,6]-s[:,1])>=.02).sum()),'union_truth_recall_below_half':int((s[:,7]<.5).sum()),'scope':'Previously viewed AMBL; frozen deterministic K=3 B0 masks; legacy nearest mapping; GT-dependent oracle, not deployable; no Yunnan.'}
    a.out.write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
