"""Partial identification of pairwise ranks under shared SPGR nuisance.
Physics benchmark only; not a tool for clinical interpretation.
"""
from itertools import product
import numpy as np

def inflow(E,c):
    return (1-E)/(1-c*E)

def nominal_ratio(raw,E,g,c,C):
    """Map corrupted measured ratios to common nominal angle (same TR)."""
    E=np.asarray(E);raw=np.asarray(raw)
    s=(C-c)/(1-c)
    P=inflow(E,C)
    return 1/(g/raw + s*P*(1-g/raw))

def slow_nominal(raw,E,g,c,C):
    known=inflow(np.asarray(E),c)*np.asarray(raw)/g
    recovered=(1-known)/(1-c*known)
    return inflow(recovered,C)/inflow(np.asarray(E),C)

def nominal_range(raw,Ebox,gbox,cbox,C):
    vals=[nominal_ratio(raw,e,g,c,C) for e,g,c in product(Ebox,gbox,cbox)]
    return np.min(vals,axis=0),np.max(vals,axis=0)

def evaluate_pair(raw, e_low, e_high, gbox, cbox,C):
    """Rank sign 1 iff patch 0 always larger; -1 iff always smaller; 0 unidentified.

    Shared scalar B1 and shared gain *within the pair*, independently bounded
    precontrast T1-decay factors. 2x... arbitrary leading dimensions.
    If any parameter choice implies an unphysical postcontrast decay,
    this certificate abstains rather than clipping or silently shrinking the box.
    """
    raw=np.asarray(raw,dtype=float);el=np.asarray(e_low,dtype=float);eh=np.asarray(e_high,dtype=float)
    gb=np.asarray(gbox,dtype=float); cb=np.asarray(cbox,dtype=float)
    if raw.shape[-1]!=2 or el.shape!=raw.shape or eh.shape!=raw.shape:
        raise ValueError('last dimension two, all shapes equal')
    if any(not np.isfinite(z).all() for z in (raw,el,eh,gb,cb)) or not np.isfinite(C):
        raise ValueError('nonfinite input')
    if (gb.shape!=(2,) or cb.shape!=(2,) or not 0<gb[0]<=gb[1] or
        not -1<=cb[0]<=cb[1]<1 or not -1<=C<1 or
        (raw<=0).any() or (el<=0).any() or (eh>=1).any() or (el>eh).any()):
        raise ValueError('invalid box')
    # P_c(E) decreases with E and increases with c. Hence this is the worst
    # implied post P<=1 condition. When not met, do not use the rectangle.
    valid=np.all(raw/gb[0]*inflow(el,cb[1])<=1.,axis=-1)
    diff=[]; vals_a=[]; vals_b=[]
    for g,c in product(gb,cb):
        qa=[nominal_ratio(raw[...,0],e,g,c,C) for e in (el[...,0],eh[...,0])]
        qb=[nominal_ratio(raw[...,1],e,g,c,C) for e in (el[...,1],eh[...,1])]
        vals_a+=qa; vals_b+=qb
        diff.extend(b**-1-a**-1 for a,b in product(qa,qb))
    d=np.asarray(diff); tol=1e-11
    sign=np.where(valid,np.where(np.min(d,axis=0)>tol,1,np.where(np.max(d,axis=0)<-tol,-1,0)),0)
    loose=np.where(valid,np.where(np.min(vals_a,axis=0)>np.max(vals_b,axis=0)+tol,1,
          np.where(np.max(vals_a,axis=0)<np.min(vals_b,axis=0)-tol,-1,0)),0)
    return sign,loose,valid

def evaluate_pair_local(raw,el,eh,gbox,cbox,C,s_offset=0.,gain_rel=0.):
    """Exact pair certification with independently bounded local deviations.

    Each region's s_i=s_common+delta_i, and g_i=g_common*z_i. All local
    parameters are in externally provided intervals, not estimated here.
    """
    # Validates the supplied common box and all array shapes.
    _,_,_=evaluate_pair(raw,el,eh,gbox,cbox,C)
    if not np.isfinite([s_offset,gain_rel]).all() or min(s_offset,gain_rel)<0 or gain_rel>=1:
        raise ValueError('invalid local margins')
    sb=sorted((C-c)/(1-c) for c in cbox)
    slo=sb[0]-s_offset;shi=sb[1]+s_offset
    if shi>=(C+1)/2:raise ValueError('local s may imply nonphysical cosine')
    c_hi=(C-slo)/(1-slo)
    raw=np.asarray(raw);el=np.asarray(el);eh=np.asarray(eh)
    ok=np.all(raw/(gbox[0]*(1-gain_rel))*inflow(el,c_hi)<=1.,axis=-1)
    dlo=np.full(raw.shape[:-1],np.inf);dhi=np.full(raw.shape[:-1],-np.inf)
    for g,s in product(gbox,sb):
        hmin=np.full(raw.shape,np.inf);hmax=np.full(raw.shape,-np.inf)
        for z,delta,e in product((1-gain_rel,1+gain_rel),(-s_offset,s_offset),(el,eh)):
            p=inflow(e,C)
            inv=(g*z)/raw+(s+delta)*p*(1-(g*z)/raw)
            hmin=np.minimum(hmin,inv);hmax=np.maximum(hmax,inv)
        dlo=np.minimum(dlo,hmin[...,1]-hmax[...,0])
        dhi=np.maximum(dhi,hmax[...,1]-hmin[...,0])
    return np.where(ok,np.where(dlo>1e-11,1,np.where(dhi<-1e-11,-1,0)),0),ok
