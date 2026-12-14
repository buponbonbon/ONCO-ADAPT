"""Open-development, same-input region headroom experiment for ONCO-ADAPT."""
from pathlib import Path
import argparse, gzip, hashlib, io, json, tarfile, time
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
import scripts.run_v5_dev_correction_benchmark as bench
from scripts.run_v5_2_g6_fresh_holdout_ambl import _build_ambl_alias_map, _match_ambl_pid, _extract_phase_idx, _canonical_resize_trilinear
from onco_adapt.imaging.phase_correction_v5 import apply_perturbation_v5, build_digital_breast_phantom
from components import predict, patterns, _oracle

ARGS=argparse.ArgumentParser()
ARGS.add_argument('--output',type=Path,required=True)
ARGS.add_argument('--phantom',action='store_true')
ARGS.add_argument('--n',type=int,default=6)
args=ARGS.parse_args()
p=Path('/tmp/onco-replay')
torch.set_num_threads(4)
device=torch.device('cpu')
actions=('0_identity','R_weighted_ngf','G_robust_gain','RG_seq')
pipe=bench.V5CandidatePipeline(Path.cwd(),device)
conditions=yaml.safe_load(Path('configs/prospective_protocol_v5_2.yaml').read_text())['perturbation_schedule']['primary_locked_stress_6']
reg_buffer={}
original_action=bench.apply_candidate_action
def trace_action(*a,**kw):
    r=original_action(*a,**kw)
    if r['action']=='RG_seq': reg_buffer['rg_image']=r['early_corr']
    return r
bench.apply_candidate_action=trace_action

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

def public_pairs():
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
                if len(done)>=args.n: break
        except (tarfile.ReadError,EOFError):
            pass

def phantom_pairs():
    for i,s in enumerate([(5,3,3),(4,2.8,2.8),(4.5,2.5,3.0),(3.5,3.2,3.2)]):
        d=build_digital_breast_phantom((24,64,64),s)
        yield f'sim{i}',(d['pre'],d['early'],s,d['lesion_mask']),None

pred={}; geo={}; hashes=hashlib.sha256(); start=time.monotonic()
for k,(pr,ea,sp,g),aliases in (phantom_pairs() if args.phantom else public_pairs()):
    geo[k]=g; pred[k]={}
    for cond in (None,conditions[0]):
        cid=cond['id'] if cond else 'clean'
        a=apply_perturbation_v5(pr,ea,sp,cond,k,device=device) if cond else {'pre_pert':pr,'early_pert':ea}
        out=pipe.run_single_scan_condition(a['pre_pert'],a['early_pert'],sp,include_baselines=True,include_tta36=False,include_b1_b2=False)
        stack=np.stack([out['masks_canon'][v]>0 for v in actions])
        extra,labels,core=predict(stack,a['pre_pert'],reg_buffer.pop('rg_image'),sp)
        for x in (stack,*extra.values(),labels): hashes.update(x.tobytes())
        masks=dict(zip(actions,stack)); masks.update(extra)
        pred[k][cid]=(masks,patterns(stack),labels,core)
        print(f'case={len(pred)} condition={cid} elapsed={time.monotonic()-start:.1f}s',flush=True)
if not pred: raise RuntimeError('No complete input pairs')
prediction_sha=hashes.hexdigest()
refs={}
if args.phantom: refs=geo
else:
    with tarfile.open(p/'sus_tum.tar.gz','r|gz') as t:
        for m in t:
            n=Path(m.name).name.lower()
            if not m.isfile() or '_bng' in n or 'benign' in n or not n.endswith(('.nii','.nii.gz')): continue
            if '_tum' not in n and '/tum/' not in f'/{m.name.lower()}/': continue
            k=_match_ambl_pid(m.name,aliases)
            if k not in pred: continue
            shp,aff,tr,flip=geo[k]; im=nii(t.extractfile(m).read())
            assert shp==im.shape and np.max(np.abs(aff-im.affine))<=1e-3
            a=np.asarray(im.dataobj)>0.5
            if tr: a=a.transpose(2,1,0)
            refs[k]=a|refs[k] if k in refs else a

def native(m,rshape,flip):
    if flip: m=m[:,::-1,:].copy()
    if m.shape==rshape: return m
    return F.interpolate(torch.from_numpy(m.astype(np.float32))[None,None],size=rshape,mode='nearest')[0,0].numpy()

def counts(ids,ref,minlength):
    flat=ids.ravel().astype(np.int32)
    return np.bincount(flat,minlength=minlength),np.bincount(flat[ref.ravel()],minlength=minlength)

rows=[]
for k,v in pred.items():
    if k not in refs or not refs[k].any(): continue
    ref=refs[k]>0; nt=int(ref.sum()); flip=False if args.phantom else geo[k][-1]
    for cid,(masks,code,labels,core) in v.items():
        sc={}
        for m,a in masks.items():
            x=native(a,ref.shape,flip)>0
            sc[m]=2*int(np.count_nonzero(x&ref))/(int(np.count_nonzero(x))+nt)
        for n,ids,c in (('pattern_oracle',code,15),('component_oracle',labels,core)):
            ns,ts=counts(native(ids,ref.shape,flip),ref,c+1)
            sc[n]=_oracle(ts[1:c],ns[1:c],nt,ts[c],ns[c])
            if n=='pattern_oracle':
                tp_union=int(ts[1:].sum())
                sc['voxel_oracle_unrestricted_in_union']=2*tp_union/(nt+tp_union)
                sc['voxel_oracle_keep_unanimous']=2*tp_union/(nt+tp_union+int(ns[c]-ts[c]))
        sc['global_action_oracle']=max(sc[a] for a in actions)
        assert sc['component_oracle']+1e-8>=sc['pattern_oracle']>=sc['global_action_oracle']-1e-8
        assert sc['component_oracle']+1e-8>=sc['local_rank']
        assert sc['voxel_oracle_unrestricted_in_union']+1e-8 >= sc['voxel_oracle_keep_unanimous'] >= sc['component_oracle']-1e-8
        rows.append((cid,sc))
res={}
for cid in ('clean','trans_6mm'):
    rr=[s for c,s in rows if c==cid]
    if not rr: continue
    res[cid]={'n':len(rr),'mean_dice':{a:float(np.mean([r[a] for r in rr])) for a in rr[0]},
              'versus_rg_seq':{a:{'wins':sum(r[a]>r['RG_seq']+1e-10 for r in rr),
                                  'ties':sum(abs(r[a]-r['RG_seq'])<=1e-10 for r in rr),
                                  'losses':sum(r[a]<r['RG_seq']-1e-10 for r in rr)}
                               for a in ('local_vote','local_rank','vote_tie_rg','component_oracle')}}
results={'cohort':'digital phantoms' if args.phantom else 'previously used public AMBL; archive prefix convenience subset; no fresh/clinical inference',
         'cases_inferred':len(pred),'scored_conditions':len(rows),'prediction_digest_before_reference_scoring':prediction_sha,
         'aggregate':res,'elapsed_s':round(time.monotonic()-start,1)}
args.output.write_text(json.dumps(results,indent=2))
print(json.dumps(results),flush=True)
