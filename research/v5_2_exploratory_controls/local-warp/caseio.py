import gzip,io,tarfile,time
import nibabel as nib
import numpy as np
import pandas as pd
from scripts.run_v5_2_g6_fresh_holdout_ambl import _build_ambl_alias_map,_match_ambl_pid,_extract_phase_idx,_canonical_resize_trilinear
def nii(b):
    b=gzip.decompress(b) if b.startswith(b'\x1f\x8b') else b
    fh=nib.FileHolder(fileobj=io.BytesIO(b))
    return nib.Nifti1Image.from_file_map({'image':fh,'header':fh})

class ChunkFeed:
    # Only read chunks after the downloader has verified Content Range and exact byte count.
    # Can start CPU inference on the first complete pair before the last range arrives.
    width=32*2**20
    count=36
    def __init__(self, p):
        self.p=p
        self.pos=0
    def read(self,n):
        if n==0: return b''
        i,inside=divmod(self.pos,self.width)
        if i>=self.count: return b''
        n=min(n,self.width-inside)
        deadline=time.monotonic()+210
        while True:
            for target,off in ((self.p/'prefix.tgz',self.pos),(self.p/'prefix.part',self.pos),(self.p/f'chunk{i:03d}',inside)):
                try:
                    if target.stat().st_size<off+n: continue
                    with target.open('rb') as f:
                        f.seek(off)
                        b=f.read(n)
                    if len(b)==n:
                        self.pos+=n
                        return b
                except FileNotFoundError:
                    pass
            if time.monotonic()>deadline: raise EOFError(f'missing verified range {i}')
            time.sleep(1)

def public_pairs(p,n):
    meta=pd.read_csv(p/'BreastDCEDL_AMBL_paitents.csv')
    aliases=_build_ambl_alias_map(meta[meta.n_tum>=1])
    tmp={}; done=set()
    with tarfile.open(fileobj=ChunkFeed(p),mode='r|gz') as t:
        try:
            for m in t:
                k=_match_ambl_pid(m.name,aliases); i=_extract_phase_idx(m.name)
                if not m.isfile() or k is None or k in done or i not in (0,1): continue
                v=tmp.setdefault(k,{})
                v[i]=t.extractfile(m).read()
                if len(v)<2: continue
                i0,i1=(nii(tmp[k][z]) for z in (0,1))
                del tmp[k]
                if i0.shape!=i1.shape or np.max(np.abs(i0.affine-i1.affine))>1e-3: continue
                tr=i0.shape[2]<=min(i0.shape[0],i0.shape[1])
                flip=tr and nib.aff2axcodes(i0.affine)[1]=='A'
                shp=i0.shape[::-1] if tr else i0.shape
                sp=i0.header.get_zooms()[::-1] if tr else i0.header.get_zooms()
                csp=tuple(float(a*b/c) for a,b,c in zip(sp,shp,(48,128,128)))
                def canon(im):
                    a=np.asarray(im.dataobj,dtype=np.float32)
                    if tr: a=a.transpose(2,1,0)
                    if flip: a=a[:,::-1,:]
                    return _canonical_resize_trilinear(a)
                data=canon(i0),canon(i1),csp,(i0.shape,i0.affine,tr,flip)
                done.add(k); yield k,data,aliases
                if len(done)>=n: break
        except (tarfile.ReadError,EOFError):
            pass

