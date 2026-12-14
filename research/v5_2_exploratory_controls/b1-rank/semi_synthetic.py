"""Stress and negative controls for pair rank, no patient data."""
import json
import numpy as np
from rank_b1 import evaluate_pair,evaluate_pair_local,inflow

def trial(seed,n,mode):
    rng=np.random.default_rng(seed)
    t0=rng.uniform(650,2100,(n,2))
    E0=np.exp(-5/t0); C=np.cos(np.deg2rad(25))
    # Pick close true enhancement pairs, challenging the rank certificate.
    target1=rng.uniform(1.035,1.95,(n,))
    target2=np.maximum(1.01,target1+rng.uniform(-.20,.20,n))
    target=np.column_stack((target1,target2))
    q=target*inflow(E0,C)
    E1=(1-q)/(1-C*q)
    cscale=rng.uniform(.8,1.2,(n,1))
    gain=rng.uniform(.9,1.1,(n,1))
    if mode=='spatial_nonshared':
        cscale=np.clip(cscale+rng.uniform(-.07,.07,(n,2)),.8,1.2)
        gain=np.clip(gain+rng.uniform(-.03,.03,(n,2)),.9,1.1)
    c=np.cos(cscale*np.deg2rad(25))
    raw=gain*inflow(E1,c)/inflow(E0,c)
    rawsign=np.sign(raw[:,0]-raw[:,1])
    truth=np.sign(target[:,0]-target[:,1])
    B=.04 if mode=='uncertain_t1' else 0.
    el=np.exp(-5/(t0*(1-B)));eh=np.exp(-5/(t0*(1+B)))
    aa,bb,ok=evaluate_pair(raw,el,eh,(.9,1.1),(np.cos(np.deg2rad(30)),np.cos(np.deg2rad(20))),C)
    # Match the known design of the simulator, not the realized ground truth.
    # Analytic conservative bound: max |ds/dbeta| over .8..1.2 is below 4,
    # use 4*0.07 rather than a data-driven fit. Relative gain <= .03/.9.
    loc,_=evaluate_pair_local(raw,el,eh,(.9,1.1),(np.cos(np.deg2rad(30)),np.cos(np.deg2rad(20))),
                              C,s_offset=.28,gain_rel=.034)
    def score(a):
        cert=a!=0
        return [int(cert.sum()),int((a[cert]!=truth[cert]).sum()),int((a[cert]!=rawsign[cert]).sum())]
    return {'shared':score(aa),'independent':score(bb),'bounded_local':score(loc),'raw':score(rawsign),'physically_feasible':int(ok.sum())}

def main():
    out={}
    for mode in ('shared_exact_t1','uncertain_t1','spatial_nonshared'):
        totals={}
        for i in range(12):
            r=trial(34011+i,4000,mode)
            for k,v in r.items():totals[k]=totals.get(k,0)+np.asarray(v)
        out[mode]={k:v.tolist() for k,v in totals.items()}
    print(json.dumps({'N_per_regime':48000,'column_order':['certified','wrong_vs_nominal_truth','reversed_vs_raw_rank'],'result':out},indent=2))
if __name__=='__main__':main()
