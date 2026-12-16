"""D2 finite action recoverability audit, train-only; not a candidate or a G3 pass."""
import argparse, io, json, time, zipfile
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.nn import functional as F
from d1 import A,PILOT,WEIGHT,sha,coarse,move,profile,raw_scores,calibrate,choose,inv,Net,ch
C=['clean','gain','motion','joint','joint_opposite']
@torch.inference_mode()
def mask(model,p,e):
    a=float(np.percentile(p[p>0],75));s=model(torch.from_numpy(ch(p,e,a)[None]));return F.interpolate(s,size=(48,128,128),mode='trilinear',align_corners=False)[0,0].numpy()>=0

def run(pilot,weights,out):
    start=time.monotonic();torch.set_num_threads(3);assert sha(pilot.read_bytes())==PILOT
    with zipfile.ZipFile(weights) as z:raw=z.read('S3_3d_gaininv_seed17.pt')
    assert sha(raw)==WEIGHT;ck=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu');m=Net(ck['in_channels'],ck['base_ch']);m.load_state_dict(ck['state_dict'],strict=True);m.eval()
    patients=[];profs=[]
    with zipfile.ZipFile(pilot) as z:
        df=pd.read_csv(io.BytesIO(z.read('splits/pilot_train_val.csv')));assert df.patient_key.nunique()==48 and df.split.value_counts().to_dict()=={'train':32,'val':16}
        for r in df[df.split=='train'].itertuples(index=False):
            pid=str(r.patient_key);assert '/' not in pid and chr(92) not in pid and '..' not in pid
            with np.load(io.BytesIO(z.read(f'data/v4_early_only/ispy2/{pid}.npz')),allow_pickle=False) as d:p,e=coarse(d['pre']),coarse(d['early'])
            with np.load(io.BytesIO(z.read(f'data/v4_references/ispy2/{pid}.npz')),allow_pickle=False) as d:y=d['mask_ref'];assert y.shape==(48,128,128) and np.isin(y,[0,1]).all();y=y.astype(bool)
            patients.append((p,e,y));profs.append(profile(p,e))
    profs=np.stack(profs);fold=np.arange(32)%4;vals=np.zeros((32,5,9));point=np.zeros((32,5),int);truth=point.copy();compat=point.copy();oracle=point.copy();robust=point.copy();mean=point.copy();margin=np.zeros((32,5));robust_score=np.zeros((32,5));mean_score=np.zeros((32,5));calls=0
    for i,(p,e,y) in enumerate(patients):
        center,scale,t=calibrate(profs[fold!=fold[i]]);g,d=(.7,-1) if i%2==0 else (1.3,1);cache={}
        for j,(gg,dd) in enumerate([(1.,0),(g,0),(1.,d),(g,d),(g,-d)]):
            s=gg*move(e,dd);scores=raw_scores(profile(p,s),center,scale);pa,ca,ids=choose(scores,t);point[i,j]=A.index(pa);compat[i,j]=A.index(ca);truth[i,j]=A.index((gg,dd));ordered=np.sort(scores);margin[i,j]=ordered[1]-ordered[0]
            masks=[]
            for k,a in enumerate(A):
                x=inv(s,a);key=sha(x.tobytes())
                if key not in cache:cache[key]=mask(m,p,x);calls+=1
                q=cache[key];masks.append(q);vals[i,j,k]=2*np.count_nonzero(q&y)/max(1,q.sum()+y.sum())
            oracle[i,j]=np.argmax(vals[i,j])
            # Robust and ordinary mean utility of mask agreement with compatible latent predictions.
            # No GT in decisions. Same hypotheses, actions, masks, threshold. Empty set means no action.
            if len(ids):
                sizes=np.array([q.sum() for q in masks]);u=np.array([[2*np.count_nonzero(q&masks[h])/max(1,sizes[k]+sizes[h]) for h in ids] for k,q in enumerate(masks)])
                diff=u-u[0];lo=diff.min(1);avg=diff.mean(1);rb=int(np.argmax(lo));av=int(np.argmax(avg));robust_score[i,j]=lo[rb];mean_score[i,j]=avg[av]
                if lo[rb]>.01:robust[i,j]=rb
                if avg[av]>.01:mean[i,j]=av
        print(f'{i+1}/32, {calls} unique forwards, {time.monotonic()-start:.1f}s',flush=True)
    def get(ix):return np.take_along_axis(vals,ix[:,:,None],axis=2)[:,:,0]
    # Match robust nonidentity count per condition with strongest ordinary mean utility ranked by score.
    matched=np.zeros_like(mean)
    for j in range(5):
        n=(robust[:,j]!=0).sum();pool=np.flatnonzero(mean[:,j]!=0);sel=pool[np.argsort(-mean_score[pool,j],kind='stable')[:n]];matched[sel,j]=mean[sel,j]
    ix=np.random.default_rng(8021).integers(32,size=(10000,32))
    from scipy.stats import beta
    def con(x):return {'delta':float(x.mean()),'ci95':np.quantile(x[ix].mean(1),[.025,.975]).tolist(),'n_gain_ge_002':int((x>=.02).sum())}
    base=vals[:,:,0];ref=get(point);known=get(truth);best=get(oracle);pols={'none':np.zeros_like(point),'point':point,'compat':compat,'known_inverse':truth,'gt_oracle':oracle,'maximin_mask':robust,'mean_mask':mean,'matched_mean':matched};results={}
    for n,a in pols.items():
        v=get(a);d=v-ref;dn=v-base;h=int((dn<-.02).any(1).sum());refsev=base[:,1:]<.5;diff=(refsev.astype(int)-(v[:,1:]<.5).astype(int)).sum(1)
        results[n]={'means':dict(zip(C,v.mean(0).tolist())),'stress_vs_none':con(dn[:,1:].mean(1)),'stress_vs_point':con(d[:,1:].mean(1)),'clean_vs_none':con(dn[:,0]),'harm_vs_none_n':h,'harm_upper95':float(beta.ppf(.95,h+1,32-h)) if h<32 else 1.,'coverage':float((a[:,1:]!=0).mean()),'actions_by_condition':dict(zip(C,(a!=0).sum(0).tolist())),'severe_rel_reduction_vs_none':float(diff.sum()/max(1,refsev.sum())),'severe_abs_reduction_vs_none':con(diff/4)}
    maxu=con((get(robust)[:,1:]-get(matched)[:,1:]).mean(1)); head=con((best[:,1:]-ref[:,1:]).mean(1));p=results['maximin_mask'];gates={'headroom_vs_point':head['delta']>=.02 and head['ci95'][0]>0 and head['n_gain_ge_002']>=16,'stress_vs_point':p['stress_vs_point']['delta']>=.02 and p['stress_vs_point']['ci95'][0]>0,'clean_NI':p['clean_vs_none']['ci95'][0]>=-.01,'harm':p['harm_upper95']<=.1,'coverage':p['coverage']>=.3,'unique_vs_matched_mean':maxu['delta']>=.01 and maxu['ci95'][0]>0,'severe':p['severe_rel_reduction_vs_none']>=.2 and p['severe_abs_reduction_vs_none']['ci95'][0]>0}
    gain=best[:,1:]-known[:,1:]; res={'status':'EXPLORATORY_TRAIN_ONLY','n':32,'n_val_semantic_reads':0,'pilot_sha256':PILOT,'weight_sha256':WEIGHT,'script_sha256':sha(Path(__file__).read_bytes()),'d1_sha256':sha(Path(__file__).with_name('d1.py').read_bytes()),'backbone_sha256':sha(Path(__file__).with_name('backbone_snapshot.py').read_bytes()),'unique_forward_calls':calls,'elapsed_seconds':time.monotonic()-start,'torch':torch.__version__,'numpy':np.__version__,'policies':results,'oracle_vs_point':head,'oracle_vs_known_inverse':con(gain.mean(1)),'n_patient_conditions_oracle_beats_known_ge_002':int((gain>=.02).sum()),'n_patient_conditions_oracle_beats_known_gt_eps':int((gain>1e-7).sum()),'n_patient_conditions':128,'maximin_vs_matched_mean':maxu,'gates':gates,'screen_pass':bool(all(gates.values()))};out.write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();[p.add_argument('--'+k,type=Path,required=True) for k in ('pilot','weights','out')];a=p.parse_args();run(a.pilot,a.weights,a.out)
