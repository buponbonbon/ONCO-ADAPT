"""Exploratory, previously used AMBL only. Do not run on unopened Yunnan."""
import re,tarfile,io,gzip,pathlib,json,sys,collections
import numpy as np
import nibabel as nb
ROOT=pathlib.Path(__file__).resolve().parent
def data(b):
    if b[:2]==bytes([31,139]): b=gzip.decompress(b)
    a=nb.Nifti1Image.from_bytes(b)
    return np.asarray(a.dataobj[::2,::2,::2],dtype=np.float32),a.affine
def read_prefix():
    path=sys.argv[1] if len(sys.argv)>1 else ROOT/'ambl_prefix.gz'
    k0=None; block={}; seen=set()
    with tarfile.open(path,'r|gz') as f:
        try:
            for t in f:
                if not t.isfile(): continue
                m=re.search(r'(\d+)sh_dce_acq(\d+)\.nii(?:\.gz)?$',t.name,re.I)
                if not m: continue
                k=str(int(m[1])); phase=int(m[2])
                if k!=k0 and k0 is not None:
                    yield k0,block
                    seen.add(k0);block={}
                if k in seen or phase in block: raise ValueError('archive repeats case or phase')
                k0=k
                block[phase]=f.extractfile(t).read()
        except (tarfile.ReadError,EOFError, gzip.BadGzipFile):
            pass
    if k0 is not None:yield k0,block
def scout(im,ref):
    pre=im[0]; p=pre[np.isfinite(pre)&(pre>0)]
    if len(p)<10000: return None
    floor=max(float(np.quantile(p,.1)),.01)
    keep=np.isfinite(im).all(axis=0)&(pre>=floor)
    ix=np.where(keep); S=len(ix[0]); gt=ref[keep]; true_count=ref.sum()
    if not np.any(gt): return None
    y=(np.log(np.maximum(im[1:][:,keep],floor))-np.log(pre[keep])).T
    Y=y.copy()
    b0=np.log(pre[keep]); bc=(b0-np.median(b0))/max(float(np.std(b0)),.01)
    xyz=[2*i/(pre.shape[k]-1)-1 for k,i in enumerate(ix)]
    # Baseline-condition and smooth anatomical drift, robustly fitted without labels.
    X=np.column_stack([np.ones(S),bc,bc**2,*xyz,*[v*v for v in xyz],xyz[0]*xyz[1],xyz[0]*xyz[2],xyz[1]*xyz[2]]).astype('float32')
    partial=np.linspace(0,S-1,min(40000,S)).astype(int); xp=X[partial]
    res=[]
    for t in range(y.shape[1]):
        yp=y[partial,t]; w=np.ones(len(yp),dtype=np.float32)
        for _ in range(5):
            a=np.linalg.solve(xp.T@(w[:,None]*xp)+np.eye(xp.shape[1]),xp.T@(w*yp))
            e=yp-xp@a
            e0=max(.01,1.4826*np.median(abs(e-np.median(e))))
            w=np.minimum(1.,1.5*e0/np.maximum(abs(e),1e-4)).astype('float32')
        res.append(((y[:,t]-X@a)/e0).astype('float32'))
    res=np.column_stack(res)
    def norm(x):
        mx=np.median(x,axis=0); sc=np.maximum(1.4826*np.median(abs(x-mx),axis=0),.01)
        return (x-mx)/sc
    N=norm(Y)
    scores={'early_logratio':N[:,0],'mean_all_phases':np.mean(N,axis=1),'median_all_phases':np.median(N,axis=1),'conditional_early':res[:,0],'conditional_median':np.median(res,axis=1)}
    out={}
    for k,v in scores.items():
        order=np.argsort(-v,kind='stable'); hit=gt[order]
        p=np.cumsum(hit)
        ap=np.sum(p[hit]/(np.flatnonzero(hit)+1))/true_count
        # Label-independent fixed budget; diagnostic only, not a deployable threshold.
        budget=max(1,S//1000)
        out[k]={'average_precision':float(ap),'dice_top_0.1pct_of_support':float(2*p[budget-1]/(budget+true_count))}
    return out
def main():
    outcomes=[]; phase_counts=[]; skip=collections.Counter(); n_series=0
    with tarfile.open(ROOT/'masks.tar.gz','r:gz') as f:
        refs=collections.defaultdict(list)
        for t in f:
            if not t.isfile():continue
            p=re.search(r'(?:^|/)sh_(\d+)_tum\.nii(?:\.gz)?$',t.name,re.I)
            if p:refs[str(int(p[1]))].append(f.extractfile(t).read())
    for k,v in read_prefix():
        n_series+=1
        if sorted(v) not in [list(range(5))]: skip['incomplete_series']+=1; continue
        if not refs[k]: skip['unmatched_reference']+=1; continue
        arr,aff=zip(*[data(v[i]) for i in sorted(v)])
        masks,ma=zip(*[data(b) for b in refs[k]])
        if any(a.shape!=arr[0].shape or not np.allclose(m,aff[0],atol=1e-3) for a,m in zip((*arr,*masks),(*aff,*ma))):skip['geometry']+=1;continue
        y=scout(np.asarray(arr),np.any(np.asarray(masks)>0,axis=0))
        if y:outcomes.append(y);phase_counts.append(len(v))
        else:skip['no_evaluable_support']+=1
    print(json.dumps({'partial_source':True,'grid_stride_each_axis':2,'file_sets_in_prefix':n_series,'scored':len(outcomes),'phase_counts':phase_counts,'skip':skip,'aggregate':{k:{m:float(np.mean([x[k][m] for x in outcomes])) for m in outcomes[0][k]} for k in outcomes[0]} if outcomes else {}},indent=2))
if __name__=='__main__':main()
