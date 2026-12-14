"""2D spatial log-ratio phantoms; development-only, no raw MRI."""
import json
import numpy as np
from interval import identified, guaranteed_action

def panel(seed,n,mode):
    rng=np.random.default_rng(seed)
    # Dimensionless normalized coordinates; no claim to correspond to scanner mm.
    lp=.55; rad=.026; sk=2; threshold=.12
    outputs=[]
    for _ in range(n):
        # Patches distributed across field with a distant dense group.
        x=np.r_[rng.normal([-.48,0],[.12,.24],(4,2)),rng.normal([.48,0],[.16,.25],(5,2))]
        t=rng.uniform([-.55,-.22],[.55,.22],size=2)
        direction=rng.normal(size=2);direction/=np.linalg.norm(direction)
        gamma=rng.uniform(-.4,.4)
        slope=rng.uniform(.18,.54) if mode!="bad_lipschitz" else rng.uniform(.7,1.3)
        bias=x@direction*slope
        h=rng.uniform(-.08,.43)
        obs=gamma+t@direction*slope+h
        anchors=gamma+bias+rng.uniform(-rad,rad,len(x))
        if mode=="clustered":
            pool=np.arange(4,9) if rng.random()<.5 else np.arange(0,4)
            bad=rng.choice(pool,2,replace=False)
        else:
            bad=rng.choice(len(x), 3 if mode=="bad_count" else 2,replace=False)
        anchors[bad]+=rng.choice([-1,1],size=len(bad))*rng.uniform(.18,1.18,len(bad))
        full=identified(anchors,rad,x,t,obs,lp,sk)
        loose=identified(anchors,rad,x,t,obs,lp,sk,pairwise=False)
        assert all(any(c<=a+1e-9 and b<=d+1e-9 for c,d in loose) for a,b in full)
        def summarized(q):
            if not q:return [0,0,np.nan,0,np.nan]
            center=(q[0][0]+q[-1][1])/2
            a=guaranteed_action(q,threshold)
            return [1,any(lo-1e-9<=h<=hi+1e-9 for lo,hi in q),q[-1][1]-q[0][0],
                    a in ("above","below"), abs(center-h)]
        med=obs-np.median(anchors)
        low=obs-np.quantile(anchors,.15)
        outputs.append((summarized(full),summarized(loose),abs(med-h),abs(low-h),
                        full!=loose))
    return outputs

def main():
    r={}
    for mode in ("generic","clustered","bad_lipschitz","bad_count"):
        x=[z for seed in (7813,10849,2887,56781,29204,62683,24923,61831,89415,90867) for z in panel(seed,120,mode)]
        d={}
        for idx,name in enumerate(("joint","independent_ref_intervals")):
            a=np.array([z[idx] for z in x])
            d[name]=dict(feasible=float(a[:,0].mean()),contains_truth=float(a[:,1].mean()),
                         mean_width_if_feasible=float(np.nanmean(a[:,2])),benchmark_decisive=float(a[:,3].mean()),
                         midpoint_mae_if_feasible=float(np.nanmean(a[:,4])))
        # Matched mask for comparing widths and error when both methods return a range.
        matched=[z for z in x if z[0][0] and z[1][0]]
        d['same_cases']={"count":len(matched),"width_joint_minus_ablation":float(np.mean([z[0][2]-z[1][2] for z in matched])),
          "mae_joint":float(np.mean([z[0][4] for z in matched])),"mae_ablation":float(np.mean([z[1][4] for z in matched])),
          "median_anchor_mae":float(np.mean([z[2] for z in matched])),
          "p15_anchor_mae":float(np.mean([z[3] for z in matched]))}
        d['sets_changed']=sum(z[4] for z in x)
        r[mode]=d
    print(json.dumps(r,indent=2))
if __name__=="__main__":main()
