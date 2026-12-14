"""Frozen two-phase residual warp pilot: compare same input and same checkpoint budget per extra candidate."""
from pathlib import Path
import argparse,hashlib,json,tarfile,time
import numpy as np
import torch
import scripts.run_v5_dev_correction_benchmark as bench
from onco_adapt.imaging.phase_correction_v5 import predict_batched_frozen_ensemble, build_digital_breast_phantom
from onco_adapt.models.invariant_representation_v4 import build_gain_invariant_early_channels
from onco_adapt.evaluation.paired_action_metrics_v5 import inverse_resample_mask_nearest_v5
from caseio import public_pairs,nii,_match_ambl_pid
from warp import nuisance,correction
from shared_dropout import shared_dropout

argp=argparse.ArgumentParser()
argp.add_argument('--output',type=Path,required=True)
argp.add_argument('--n',type=int,default=4)
argp.add_argument('--phantom',action='store_true')
args=argp.parse_args()
scratch=Path('/tmp/onco-replay')
torch.set_num_threads(4)
device=torch.device('cpu')
pipe=bench.V5CandidatePipeline(Path.cwd(),device)
modes=['symmetric','one_sided','validated']
rg={}
orig=bench.apply_candidate_action
def trace(*a,**kw):
    v=orig(*a,**kw)
    if v['action']=='RG_seq': rg['vol']=v['early_corr']
    return v
bench.apply_candidate_action=trace

def phantom():
    z=build_digital_breast_phantom((24,64,64),(5,3,3))
    yield 'phantom',(z['pre'],z['early'],z['spacing_dhw_mm'],z['lesion_mask']),None

pred={}; geo={}; stats={}; h=hashlib.sha256(); t0=time.monotonic()
for k,(pre,early,sp,g),aliases in (phantom() if args.phantom else public_pairs(scratch,args.n)):
    pred[k]={}; geo[k]=g; stats[k]={}
    for c,e in [('clean',early),('smooth_motion_le_4mm',nuisance(early,sp)[0])]:
        out=pipe.run_single_scan_condition(pre,e,sp,include_baselines=True,include_tta36=False,include_b1_b2=False)
        e0=rg.pop('vol')
        alters=[correction(pre,e0,sp,m) for m in modes]
        curves=[build_gain_invariant_early_channels(pre,x,eta=.05)[0] for x in [e0,*[z[0] for z in alters]]]
        with shared_dropout(pipe.s4_models):
            mcs=predict_batched_frozen_ensemble(pipe.s4_models,curves,sp,device,mc_per_model=3,threshold=pipe.th_s4,base_seed=2026)
        old=out['masks_canon']
        base={k:old[k]>0 for k in ('0_identity','R_weighted_ngf','G_robust_gain','RG_seq')}
        union=np.logical_or.reduce(list(base.values()))
        new={m:v['consensus_mask']>0 for m,v in zip(['RG_matched_mc',*modes],mcs)}
        stats[k][c]={'fraction_new_outside_v52_union':{m:float(np.count_nonzero(v&~union)/max(1,np.count_nonzero(v))) for m,v in new.items()},
                     'active_warp_fraction':{m:z[2] for m,z in zip(modes,alters)}}
        pred[k][c]={**base,**new}
        for mask in pred[k][c].values(): h.update(np.packbits(mask).tobytes())
        print('case',len(pred),c,'elapsed',round(time.monotonic()-t0,1),flush=True)
assert pred
digest=h.hexdigest()
refs={}
if args.phantom: refs=geo
else:
    with tarfile.open(scratch/'sus_tum.tar.gz','r|gz') as t:
        for m in t:
            bn=Path(m.name).name.lower()
            if not m.isfile() or '_bng' in bn or 'benign' in bn or not bn.endswith(('.nii','.nii.gz')): continue
            if '_tum' not in bn and '/tum/' not in f'/{m.name.lower()}/': continue
            k=_match_ambl_pid(m.name,aliases)
            if k not in pred: continue
            shp,aff,tr,flip=geo[k]; im=nii(t.extractfile(m).read())
            assert shp==im.shape and np.max(np.abs(aff-im.affine))<=1e-3
            r=np.asarray(im.dataobj)>0.5
            if tr: r=r.transpose(2,1,0)
            refs[k]=r|refs[k] if k in refs else r
rows={}
for k,pp in pred.items():
    if k not in refs or not refs[k].any(): continue
    ref=refs[k]>0
    trflip=False if args.phantom else geo[k][-1]
    for c,ms in pp.items():
        d={}
        previous_union=np.logical_or.reduce([ms[m] for m in ('0_identity','R_weighted_ngf','G_robust_gain','RG_seq')])
        native_union=inverse_resample_mask_nearest_v5(previous_union[:,::-1,:].copy() if trflip else previous_union,ref.shape)>0
        nr=int(ref.sum())
        for a,y in ms.items():
            if trflip: y=y[:,::-1,:].copy()
            n=inverse_resample_mask_nearest_v5(y,ref.shape)>0
            d[a]=2*int(np.count_nonzero(ref&n))/(nr+int(n.sum()))
            if a in ['RG_matched_mc',*modes]:
                stats[k][c].setdefault('GTpositive_native_voxels_added_outside_old_union',{})[a]=int(np.count_nonzero(ref&n&~native_union))
        rows.setdefault(c,[]).append((d,stats[k][c]))
res={}
for c,rr in rows.items():
    res[c]={'n':len(rr),
            'mean_dice':{a:float(np.mean([v[a] for v,_ in rr])) for a in rr[0][0]},
            'mean_paired_delta_vs_rg_matched':{m:float(np.mean([v[m]-v['RG_matched_mc'] for v,_ in rr])) for m in modes},
            'wins_ties_losses_vs_rg_matched':{m:[sum(v[m]>v['RG_matched_mc']+1e-10 for v,_ in rr),
                                                sum(abs(v[m]-v['RG_matched_mc'])<=1e-10 for v,_ in rr),
                                                sum(v[m]<v['RG_matched_mc']-1e-10 for v,_ in rr)] for m in modes},
            'mean_fraction_new_outside_union':{m:float(np.mean([v['fraction_new_outside_v52_union'][m] for _,v in rr])) for m in ['RG_matched_mc',*modes]},
            'mean_warp_fraction':{m:float(np.mean([v['active_warp_fraction'][m] for _,v in rr])) for m in modes},
            'GTpositive_native_voxels_added_outside_old_union_total':{m:sum(v['GTpositive_native_voxels_added_outside_old_union'][m] for _,v in rr) for m in ['RG_matched_mc',*modes]}}
summary={'scope':'synthetic reference phantom' if args.phantom else 'previously inspected public AMBL convenience prefix; retrospective development only','inferred':len(pred),'aggregate':res,'prediction_sha_before_score':digest,'time_s':round(time.monotonic()-t0,1)}
args.output.write_text(json.dumps(summary,indent=2))
print(json.dumps(summary),flush=True)
