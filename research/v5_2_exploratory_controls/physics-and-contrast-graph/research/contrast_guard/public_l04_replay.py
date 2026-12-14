"""Exploratory public L04 table: different actions/backbone, not PK-STOP confirmation."""
from pathlib import Path
import argparse,json
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from guard import ContrastGuard

OUT=['v1_raw_dice','v2_raw_dice','v2_small50_dice','v2_small100_dice','v2_lcc_dice']
# Strict allowlist, no GT volume, mask-vs-reference metrics, or late-phase signals.
X=['v1_raw_pred_vol_cm3','v2_raw_pred_vol_cm3','v2_small50_pred_vol_cm3',
   'v2_small100_pred_vol_cm3','v2_lcc_pred_vol_cm3','v2_raw_n_components',
   'v2_raw_n_components_ge50','v2_raw_n_components_ge100',
   'v2_raw_largest_component_fraction','v2_raw_second_largest_component_fraction']
ACTION=[0,1,2,3,4]

def calc(df):
    x=df[X].to_numpy(dtype=float)
    y=df[OUT].to_numpy(dtype=float)
    keep=np.isfinite(x).all(axis=1)&np.isfinite(y).all(axis=1)
    groups=df.cohort.astype(str).to_numpy()
    meta=df.case_id.astype(str)
    if not meta.is_unique:raise ValueError('duplicated cases')
    # Same public (historical) results evaluated under fixed cohort-out tests.
    result=[]
    for fold,group in enumerate(sorted(set(groups))):
        idx=np.flatnonzero(keep & (groups!=group))
        ii=np.flatnonzero(keep & (groups==group))
        idx=np.random.default_rng(11804+fold).permutation(idx)
        k=len(idx)*2//3
        dev,cal=idx[:k],idx[k:]
        models=[make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(x[dev],y[dev,i]) for i in ACTION]
        f=np.stack([m.predict(x) for m in models],axis=1)
        point=f[:,None,:]-f[:,:,None]
        # Fit a different feature subset for each pair: measurements of both
        # candidate volumes and the same frozen mask component summaries.
        pred=np.zeros_like(point)
        for i in ACTION:
            for j in ACTION[i+1:]:
                z=x[:,[i,j,*range(5,10)]]
                r=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(z[dev],y[dev,j]-y[dev,i])
                pred[:,i,j]=r.predict(z)
                pred[:,j,i]=-pred[:,i,j]
        def band(p):
            delta=y[:,None,:]-y[:,:,None]
            w=np.maximum(.01,np.quantile(abs((delta-p)[dev]),.75,axis=0))
            return w
        mask=np.zeros((5,5),bool);mask[1:4,0]=True;mask[1:4,4]=True
        eligible=[False,True,True,True,False]
        def evalone(p,g,closure):
            a,e=g.select(p[ii],eligible=eligible,closure=closure)
            v=y[ii,a];delta=v-y[ii,0]
            return dict(coverage=float(e.mean()),mean_dice=float(v.mean()),delta_vs_unchanged=float(delta.mean()),
                        delta_vs_LCC=float((v-y[ii,4]).mean()),harm_gt_002=float((delta<-.02-1e-10).mean()))
        w=band(pred);ws=band(point)
        full=ContrastGuard.fit(pred[cal,None],y[cal,None],w)
        direct=ContrastGuard.fit(pred[cal,None],y[cal,None],w,mask=mask)
        absbase=ContrastGuard.fit(point[cal,None],y[cal,None],ws,mask=mask)
        result.append(dict(cohort=group,n=len(ii),ncal=len(cal),raw=float(y[ii,0].mean()),
            LCC=float(y[ii,4].mean()),closure=evalone(pred,full,True),
            same_band_raw=evalone(pred,full,False),direct=evalone(pred,direct,False),
            absolute=evalone(point,absbase,False)))
    return {'provided_rows':len(df),'rows_with_finite_allowlisted_fields':int(keep.sum()),'folds':result}

if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--csv',required=True,type=Path);a=q.parse_args()
    print(json.dumps(calc(pd.read_csv(a.csv,usecols=['case_id','cohort',*OUT,*X])),indent=2))
