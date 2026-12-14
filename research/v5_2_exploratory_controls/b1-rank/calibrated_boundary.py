"""Synthetic falsification of whether hardware calibration can change a rank."""
import json
import numpy as np
from rank_b1 import inflow,evaluate_pair

def run():
    rng=np.random.default_rng(271231)
    n=55000;theta=np.deg2rad(25);C=np.cos(theta)
    t=rng.uniform(650,2250,(n,2))
    E=np.exp(-5/t)
    a=rng.uniform(1.06,1.92,n)
    truth=np.column_stack((a,a+rng.uniform(-.025,.025,n)))
    target=inflow(E,C)*truth
    e1=(1-target)/(1-C*target)
    g=rng.uniform(.999,1.001,(n,1))
    ans=[]
    for hc in (.8,1.2):
        ca=np.cos(rng.uniform(hc-.005,hc+.005,(n,1))*theta)
        raw=g*inflow(e1,ca)/inflow(E,ca)
        raw_rank=np.sign(raw[:,0]-raw[:,1]); tr=np.sign(truth[:,0]-truth[:,1])
        for ut in (0,.04):
            el=np.exp(-5/(t*(1-ut)));eh=np.exp(-5/(t*(1+ut)))
            cc=tuple(sorted(np.cos(theta*np.array([hc-.005,hc+.005]))))
            j,ind,_=evaluate_pair(raw,el,eh,(.999,1.001),cc,C)
            def count(a):
                cert=a!=0
                return dict(certified=int(cert.sum()),wrong=int(np.count_nonzero(cert&(a!=tr))),
                            beneficial_reversals=int(np.count_nonzero(cert&(a==tr)&(a!=raw_rank))))
            ans.append(dict(N=n,B1=hc,relative_T1_error=ut,raw=count(raw_rank),joint=count(j),independent=count(ind)))
    return ans
if __name__=='__main__':print(json.dumps(run(),indent=2))
