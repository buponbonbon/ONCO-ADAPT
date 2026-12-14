"""Frozen development-only synthetic comparison. No patient-level claims."""
import json
import numpy as np
from guard import ContrastGuard

def panels(rng,n,regime):
    # Five columns: unchanged, align, gain, both, and external anchor.
    shape=(n,7)
    motion=rng.uniform(.0,.20,shape)
    gain=rng.uniform(.0,.15,shape)
    mix=rng.normal(0,.03,shape)
    base=rng.uniform(.48,.77,(n,1))-.5*(motion+gain)
    align=base+motion-.035
    intensity=base+gain-.032
    joint=base+motion+gain-.072+mix
    b7=base+np.maximum(motion-.035,gain-.032)-.01
    y=np.stack((base,align,intensity,joint,b7),axis=-1).clip(0,1)
    w=np.ones((5,5))*.024
    if regime=="structured":
        # Relative action edges are more predictable than direct J-vs-identity.
        w[3,0]=w[0,3]=.095
        for a,b in ((3,1),(3,2),(1,0),(2,0),(3,4),(4,1),(4,2)):
            w[a,b]=w[b,a]=.014
    elif regime=="noisy_anchor":
        w[:,4]=w[4,:]=.085
    # Factor common patient noise to avoid mimicking independent repeated measures.
    err=.45*rng.normal(size=(n,1,5,5))+.80*rng.normal(size=(n,7,5,5))
    err=(err-np.swapaxes(err,-1,-2))/np.sqrt(2)
    p=y[...,None,:]-y[...,:,None]+err*w
    e2=.020*rng.normal(size=y.shape)
    absolute=y+e2
    return p,y,w,absolute

def obs(name,actions,executed,y,metrics):
    outcome=np.take_along_axis(y,actions[...,None],axis=-1)[...,0]
    active=(executed & ((outcome<y[...,0]-.02-1e-10)|(outcome<y[...,4]-.01-1e-10)))
    vals=np.array([active.any(axis=1).mean(),executed.mean(),(outcome-y[...,0]).mean(),
                   (outcome-y[...,4]).mean()])
    metrics.setdefault(name,[]).append(vals)

def compare():
    seeds=(329,778,1358,7182,9088,22904,51445,91995,112010,119109,167129,206602,
           229532,301330,318001,462401,637201,832686,993106,1030278)
    results={}
    for regime in ("structured","homogeneous","noisy_anchor"):
        metrics={};qv=[]
        for seed in seeds:
            rng=np.random.default_rng(seed)
            p,y,w,f=panels(rng,92,regime); p1,y1,w,f1=panels(rng,600,regime)
            ok=np.array([False,True,True,True,False])
            g=ContrastGuard.fit(p,y,w)
            qv.append(g.q)
            for force in [False,True]:
                a,x=g.select(p1,closure=force,eligible=ok)
                obs("closure" if force else "same_band_no_closure",a,x,y1,metrics)
            # Calibrate fewer anchor contrasts separately: controls for the
            # weaker multiplicity burden of the direct two-anchor alternative.
            mask=np.zeros((5,5),dtype=bool);mask[1:4,0]=True;mask[1:4,4]=True
            g2=ContrastGuard.fit(p,y,w,mask=mask)
            a,x=g2.select(p1,closure=False,eligible=ok)
            obs("direct_two_anchor_recalibrated",a,x,y1,metrics)
            af=f[...,None,:]-f[...,:,None]
            af1=f1[...,None,:]-f1[...,:,None]
            g3=ContrastGuard.fit(af,y,np.ones((5,5)),mask=mask)
            a,x=g3.select(af1,closure=False,eligible=ok)
            obs("point_utility_two_anchor_recalibrated",a,x,y1,metrics)
        ev={k:dict(zip(("patient_any_executed_violation","coverage","mean_gain_vs_unchanged","mean_gain_vs_anchor"),np.mean(v,axis=0).tolist())) for k,v in metrics.items()}
        results[regime]=ev
    return {"seed_count":len(seeds),"patients_per_seed":600,"calibration_patients_per_seed":92,"modes":results}

if __name__=='__main__': print(json.dumps(compare(),indent=2))
