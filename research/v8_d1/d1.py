"""Exploratory D1: finite nuisance compatibility, patient-crossfit, aggregate only."""
import argparse, hashlib, io, json, zipfile, time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.nn import functional as F
from scipy.ndimage import shift
from scipy.stats import beta
from backbone_snapshot import Net,ch
PILOT='425dcb43b04f8c138519846cb4b58900f7db9c0719de12bec51200aebf938b84'
WEIGHT='6a44952371462359abe5e9263c3d7316974c4fed87641a25f6f825c3650061f4'
A=[(1.,0),(1.,-1),(1.,1),(.7,0),(.7,-1),(.7,1),(1.3,0),(1.3,-1),(1.3,1)]
C=['clean','gain','motion','joint','joint_opposite','ood_gain']
POL=['none','point','compat','blind','oracle_known','matched_point']
def sha(x):return hashlib.sha256(x).hexdigest()
def coarse(a):return a.astype(np.float32).reshape(24,2,64,2,64,2).mean((1,3,5))
def move(a,d):return shift(a,(0,d,0),order=1,mode='constant',prefilter=False) if d else a
def profile(p,e):
    cut=np.median(p[p>0]); rows=[]
    for d in (0,-1,1):
        q=move(e,-d); m=(p>=cut)&(p>0)&(q>0)
        if m.sum()<100:raise ValueError('insufficient overlap')
        v=np.log(q[m]/p[m]); med=float(np.median(v)); mad=float(np.median(abs(v-med))); rows.append((med,mad))
    return np.array(rows)
def raw_scores(prof,center,scale):
    # gain absolute deviation + relative shift dispersion; fixed weights, no segmentation labels
    return np.array([abs(prof[(0,-1,1).index(d),0]-np.log(g)-center)/scale + (prof[(0,-1,1).index(d),1]-prof[:,1].min())/.025 for g,d in A])
def calibrate(profs):
    x=profs[:,0,0]; center=float(np.median(x));scale=max(.03,float(1.4826*np.median(abs(x-center))))
    scores=np.array([raw_scores(p,center,scale)[0] for p in profs]); return center,scale,float(np.quantile(scores,.9,method='higher'))
def choose(scores,t):
    ids=np.flatnonzero(scores<=t); point=A[int(np.argmin(scores))]
    if not len(ids):return point,A[0],ids
    gs={A[i][0] for i in ids};ds={A[i][1] for i in ids}
    return point,(next(iter(gs)) if len(gs)==1 else 1.,next(iter(ds)) if len(ds)==1 else 0),ids
def inv(e,a):g,d=a;return move(e/g,-d)
def blind(e,prof):
    j=int(np.argmin(prof[:,1]));d=(0,-1,1)[j];return move(e,-d)/np.clip(np.exp(prof[j,0]),.7,1.3)
@torch.inference_mode()
def dice(model,p,e,y):
    a=float(np.percentile(p[p>0],75));s=model(torch.from_numpy(ch(p,e,a)[None]));q=F.interpolate(s,size=y.shape,mode='trilinear',align_corners=False)[0,0].numpy()>=0
    return float(2*np.count_nonzero(q&y)/max(1,q.sum()+y.sum()))
def run(pilot,weights,out):
    start=time.monotonic();torch.set_num_threads(3);assert sha(pilot.read_bytes())==PILOT
    with zipfile.ZipFile(weights) as z:raw=z.read('S3_3d_gaininv_seed17.pt')
    assert sha(raw)==WEIGHT;ck=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu');model=Net(ck['in_channels'],ck['base_ch']);model.load_state_dict(ck['state_dict'],strict=True);model.eval()
    patients=[]; profiles=[]
    with zipfile.ZipFile(pilot) as z:
        df=pd.read_csv(io.BytesIO(z.read('splits/pilot_train_val.csv'))); assert df.patient_key.nunique()==48 and df.split.value_counts().to_dict()=={'train':32,'val':16}
        for r in df[df.split=='train'].itertuples(index=False):
            pid=str(r.patient_key);assert '/' not in pid and chr(92) not in pid and '..' not in pid
            with np.load(io.BytesIO(z.read(f'data/v4_early_only/ispy2/{pid}.npz')),allow_pickle=False) as d:p,e=coarse(d['pre']),coarse(d['early'])
            with np.load(io.BytesIO(z.read(f'data/v4_references/ispy2/{pid}.npz')),allow_pickle=False) as d:y=d['mask_ref'];assert y.shape==(48,128,128) and np.isin(y,[0,1]).all();y=y.astype(bool)
            patients.append((p,e,y)); profiles.append(profile(p,e))
    profiles=np.stack(profiles); folds=np.arange(32)%4
    # Fit calibration on other 24 patients. These are training patients of S3, not independent evaluation.
    vals=np.zeros((32,len(C),len(POL))); acts=np.zeros_like(vals,dtype=bool); margins=np.zeros((32,len(C))); truth_in=np.zeros((32,len(C)),bool); nonempty=np.zeros_like(truth_in); exact=np.zeros_like(truth_in); calls=0
    for i,(p,e,y) in enumerate(patients):
        center,scale,t=calibrate(profiles[folds!=folds[i]])
        g,d=(.7,-1) if i%2==0 else (1.3,1)
        for j,(gg,dd) in enumerate([(1.,0),(g,0),(1.,d),(g,d),(g,-d),(.55 if i%2==0 else 1.6,d)]):
            s=gg*move(e,dd); prof=profile(p,s);scores=raw_scores(prof,center,scale);point,compat,ids=choose(scores,t);truth_in[i,j]= (gg,dd) in [A[k] for k in ids];nonempty[i,j]=len(ids)>0;exact[i,j]=compat==(gg,dd)
            ordered=np.sort(scores);margins[i,j]=ordered[1]-ordered[0]
            cache={}
            for k,action in enumerate([A[0],point,compat,None,(gg,dd)]):
                key=action
                if key not in cache:cache[key]=dice(model,p,blind(s,prof) if action is None else inv(s,action),y);calls+=1
                vals[i,j,k]=cache[key];acts[i,j,k]=action!=A[0]
        print(f'{i+1}/32, {calls} forwards, {time.monotonic()-start:.1f}s',flush=True)
    # Transductive matched-action-rate diagnostic: within each condition, top margin among nonidentity point actions; label-free ranking. No deployment claim.
    for j in range(len(C)):
        n=int(acts[:,j,2].sum());pool=np.flatnonzero(acts[:,j,1]);sel=pool[np.argsort(-margins[pool,j],kind='stable')[:n]]
        vals[:,j,5]=vals[:,j,0];vals[sel,j,5]=vals[sel,j,1];acts[sel,j,5]=True
    assert np.isfinite(vals).all();ix=np.random.default_rng(8011).integers(32,size=(10000,32))
    def con(d):return {'delta':float(d.mean()),'ci95':np.quantile(d[ix].mean(1),[.025,.975]).tolist()}
    def harm(d):
        n=int((d<-.02).any(1).sum());return {'n':n,'upper95':float(beta.ppf(.95,n+1,32-n)) if n<32 else 1.}
    results={}
    for k,name in enumerate(POL):
        dd=vals[:,:,k]-vals[:,:,0];sev=vals[:,1:5,k]<.5;ref=vals[:,1:5,0]<.5;diff=(ref.astype(int)-sev.astype(int)).sum(1);coverage=float(acts[:,1:5,k].mean());results[name]={'mean_by_condition':dict(zip(C,vals[:,:,k].mean(0).tolist())),'stress_vs_none':con(dd[:,1:5].mean(1)),'clean_vs_none':con(dd[:,0]),'ood_vs_none':con(dd[:,5]),'harm_including_clean':harm(dd[:,:5]),'stress_coverage':coverage,'severe_relative_reduction':float(diff.sum()/max(1,ref.sum())),'severe_abs_reduction_ci':con(diff/4),'actions_by_condition':dict(zip(C,acts[:,:,k].sum(0).tolist()))}
    p=results['compat'];unique=con((vals[:,1:5,2]-vals[:,1:5,5]).mean(1));vs_point=con((vals[:,1:5,2]-vals[:,1:5,1]).mean(1));gates={'stress_signal':p['stress_vs_none']['delta']>=.02 and p['stress_vs_none']['ci95'][0]>0,'clean_NI':p['clean_vs_none']['ci95'][0]>=-.01,'harm':p['harm_including_clean']['upper95']<=.10,'coverage':p['stress_coverage']>=.30,'unique_vs_matched_point':unique['delta']>=.01 and unique['ci95'][0]>0,'severe':p['severe_relative_reduction']>=.20 and p['severe_abs_reduction_ci']['ci95'][0]>0}
    res={'status':'EXPLORATORY_TRAIN_ONLY','pilot_sha256':PILOT,'weight_sha256':WEIGHT,'n':32,'n_val_semantic_reads':0,'forward_calls':calls,'script_sha256':sha(Path(__file__).read_bytes()),'backbone_sha256':sha(Path(__file__).with_name('backbone_snapshot.py').read_bytes()),'torch':torch.__version__,'numpy':np.__version__,'elapsed_seconds':time.monotonic()-start,'policies':results,'compat_vs_matched_point':unique,'compat_vs_point':vs_point,'truth_in_set_counts':dict(zip(C,truth_in.sum(0).tolist())),'nonempty_counts':dict(zip(C,nonempty.sum(0).tolist())),'correct_action_counts':dict(zip(C,exact.sum(0).tolist())),'screen_gates':gates,'screen_pass':bool(all(gates.values()))}
    out.write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();[p.add_argument('--'+k,type=Path,required=True) for k in ('pilot','weights','out')];a=p.parse_args();run(a.pilot,a.weights,a.out)
