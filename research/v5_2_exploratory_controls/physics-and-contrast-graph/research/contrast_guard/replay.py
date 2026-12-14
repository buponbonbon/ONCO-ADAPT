"""Replay from de-identified cached scores and Dice; no image upload or training."""
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
from scipy.stats import beta
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from guard import ContrastGuard

ACTIONS=("identity","R","G","RG","B7")
# Fixed conceptual input: [3 frozen F3 gains,
# B7 selected action one-hot, 4 eligibility flags]. Extra feature engineering must create a new protocol.
def load(path,expected_schedule=None):
    with np.load(path,allow_pickle=False) as z:
        a={key:z[key] for key in ("patient_hash","condition","scores","b7_action","utility","valid","A2","A4","B13")}
    h=a["patient_hash"].astype(str)
    f,y,v=a["scores"],a["utility"],a["valid"]
    names=a["condition"].astype(str).tolist()
    n=len(h)
    if n==0 or f.shape!=(n,7,3) or y.shape!=(n,7,5) or v.shape!=y.shape or len(set(names))!=7:
        raise ValueError("Wrong shape / incomplete schedule; see EXPERIMENT.md")
    if names[0]!="clean" or (expected_schedule is not None and names!=expected_schedule):
        raise ValueError("clean must be first and schedule identical across panels")
    if not all(re.fullmatch("[a-f0-9]{64}",k) for k in h) or len(set(h))!=n:
        raise ValueError("Expected one opaque SHA256 patient key per patient")
    if not all(np.isfinite(t).all() for t in (f,y,v,a['A2'],a['A4'],a['B13'])):
        raise ValueError("Nonfinite field, stop; do not drop patients")
    if np.any((v!=0)&(v!=1)) or not np.all((y>=0)&(y<=1)):
        raise ValueError("Invalid validity flag or Dice")
    act=a["b7_action"]
    if act.shape!=(n,7) or not np.issubdtype(act.dtype,np.integer) or np.any((act<0)|(act>3)):
        raise ValueError("B7 action must be integer [0..3]")
    if not np.all(v[...,0]) or not np.all(v[...,4]):
        raise ValueError("Anchors required for every row")
    for k in ("A2","A4","B13"):
        if a[k].shape!=(n,7) or not np.all((a[k]>=0)&(a[k]<=1)):
            raise ValueError(f"Invalid policy outcome {k}")
    return h,names,np.concatenate((f,np.eye(4)[act],v[...,1:]),axis=-1),y,v.astype(bool),{k:a[k] for k in ("A2","A4","B13")}

def fit(devx,devy,testxs):
    """Patient-blocked OOF edge scales from DEV only; never uses calibration labels."""
    n,cond,m=devx.shape
    idx=tuple((i,j) for i in range(5) for j in range(i+1,5))
    dy=np.stack([devy[...,j]-devy[...,i] for i,j in idx],axis=-1)
    def model(x,y):
        return make_pipeline(StandardScaler(),Ridge(alpha=10.)).fit(x.reshape(-1,m),y.reshape(-1,len(idx)))
    oof=np.empty_like(dy)
    for tr,te in KFold(5,shuffle=True,random_state=1420).split(np.arange(n)):
        oof[te]=model(devx[tr],dy[tr]).predict(devx[te].reshape(-1,m)).reshape(-1,cond,len(idx))
    scale=np.maximum(.005,np.quantile(np.abs(dy-oof),.75,axis=(0,1)))
    w=np.ones((5,5))
    mod=model(devx,dy)
    ans=[]
    for xx in testxs:
        p=np.zeros(xx.shape[:-1]+(5,5))
        pp=mod.predict(xx.reshape(-1,m)).reshape(xx.shape[:-1]+(len(idx),))
        for z,(i,j) in enumerate(idx):
            w[i,j]=w[j,i]=scale[z];p[...,i,j]=pp[...,z];p[...,j,i]=-pp[...,z]
        ans.append(p)
    return w,ans

def mean_delta(a,b,rng):
    v=(a-b).mean(axis=1)
    boots=v[rng.integers(len(v),size=(10000,len(v)))].mean(axis=1)
    return [float(v.mean()),*map(float,np.quantile(boots,[.025,.975]))]

def details(yy,decision,execute):
    take=np.take_along_axis(yy,decision[...,None],axis=-1)[...,0]
    return take,execute

def evaluate(dev,cal,test):
    keys=[set(o[0]) for o in (dev,cal,test)]
    if any(keys[i]&keys[j] for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError("Patient cross-split overlap")
    w,(cp,tp)=fit(dev[2],dev[3],(cal[2],test[2]))
    y=test[3]
    # All methods receive identical predictions, actions, outer patient unit,
    # tolerances, and no test-based thresholds.
    full=ContrastGuard.fit(cp,cal[3],w)
    mask=np.zeros((5,5),dtype=bool);mask[1:4,0]=True;mask[1:4,4]=True
    direct=ContrastGuard.fit(cp,cal[3],w,mask=mask)
    opts=test[4] & np.array([False,True,True,True,False])
    dct={}
    for name,model,c in (("closure",full,True),("same_band_direct",full,False),
                         ("direct_recalibrated",direct,False)):
        dct[name]=details(y,*model.select(tp,eligible=opts,closure=c))
    n=len(y); result={}
    for name,(out,active) in dct.items():
        harm=(out<y[...,0]-.02-1e-10).any(axis=1); hits=int(harm.sum())
        comp=(active&(out<y[...,4]-.01-1e-10)).any(axis=1)
        result[name]={
            "stress_coverage":float(active[:,1:].mean()),
            "patient_any_vs_identity":hits/n,
            "patient_any_vs_identity_upper95":float(beta.ppf(.95,hits+1,n-hits)) if hits<n else 1.,
            "patient_any_executed_vs_B7":float(comp.mean()),
            "stress_delta_vs_B7":mean_delta(out[:,1:],y[:,1:,4],np.random.default_rng(842)),
            "clean_delta_vs_identity":mean_delta(out[:,:1],y[:,:1,0],np.random.default_rng(842)),
        }
        for m,a in [("matched_direct",dct["direct_recalibrated"][0]),*test[5].items()]:
            result[name]["stress_delta_vs_"+m]=mean_delta(out[:,1:],a[:,1:],np.random.default_rng(842))
        baseline_severe=(y[:,1:,0]<.50).mean()
        result[name]["severe_failure_reduction_vs_B0"]=float(1-(out[:,1:]<.50).mean()/baseline_severe) if baseline_severe else None
    return {"n_dev_cal_test":[len(o[0]) for o in (dev,cal,test)],"conditions":dev[1],
            "results":result,"quantiles":{"graph":full.q if np.isfinite(full.q) else None,
                                          "direct":direct.q if np.isfinite(direct.q) else None}}

def main():
    p=argparse.ArgumentParser()
    for k in ("dev","cal","test"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    d=load(a.dev);c=load(a.cal,d[1]);t=load(a.test,d[1]);r=evaluate(d,c,t)
    r['input_sha256']={}
    for k in ('dev','cal','test'):
        with getattr(a,k).open('rb') as f:r['input_sha256'][k]=hashlib.file_digest(f,'sha256').hexdigest()
    print(json.dumps(r,indent=2,allow_nan=False))
if __name__=="__main__":main()
