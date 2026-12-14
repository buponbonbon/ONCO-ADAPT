"""Fixed, exploratory two-phase postprocessor; requires no reference mask."""
import numpy as np
from scipy import ndimage as ndi

def patterns(stack):
    return np.sum(stack.astype(np.uint8)*np.array([1,2,4,8],np.uint8)[:,None,None,None],axis=0).astype(np.uint8)

def regions(code):
    # Only connected components of an exact intervention membership pattern.
    idx=np.zeros_like(code,dtype=np.int32)
    offset=0
    for k in range(1,15):
        labels,n=ndi.label(code==k)
        active=labels>0
        idx[active]=labels[active]+offset
        offset+=n
    idx[code==15]=offset+1
    return idx,offset+1

def _oracle(tp,size,ref_total,fixed_tp=0,fixed_size=0):
    # Exact weighted-prefix maximization of conditional, deterministic Dice.
    # Any Dinkelbach optimum includes all blocks of purity > D*/2;
    # ties at D*/2 may be freely included or excluded.
    tp=np.asarray(tp,dtype=float)
    size=np.asarray(size,dtype=float)
    valid=size>0
    tp,size=tp[valid],size[valid]
    order=np.argsort(-(tp/size),kind='stable')
    t=fixed_tp+np.r_[0,np.cumsum(tp[order])]
    d=ref_total+fixed_size+np.r_[0,np.cumsum(size[order])]
    return float(np.max(np.divide(2*t,d,out=np.zeros_like(t),where=d>0)))

def predict(stack,pre,registered,spacing):
    code=patterns(stack)
    labels,core=regions(code)
    base=stack[3].copy()
    votes=np.sum(stack,axis=0)
    extra=dict(vote_tie_rg=(votes>2)|((votes==2)&base),
               union=(votes>0),intersection=(votes==4))
    stable=base.copy()
    fusion=base.copy()
    if not base.any(): return dict(**extra,local_vote=stable,local_rank= fusion),labels,core
    pos=pre[(pre>0)&(registered>0)]
    if not len(pos): return dict(**extra,local_vote=stable,local_rank=fusion),labels,core
    eps=max(.05*float(np.median(pos)),1e-5)
    valid=(pre>eps)&(registered>eps)
    e=np.log(np.maximum(registered,eps)/np.maximum(pre,eps))
    dist=ndi.distance_transform_edt(~base,sampling=spacing)
    support=np.sum(stack,axis=0)
    votes_up=0; votes_down=0; fused_up=0; fused_down=0
    cap=max(1,int(.25*int(base.sum())))
    for ix,sl in enumerate(ndi.find_objects(labels),start=1):
        if sl is None or ix==core: continue
        hit=(labels[sl]==ix)
        n=int(hit.sum())
        flags=int(code[sl][hit][0]); count=flags.bit_count()
        add=not bool(flags&8)
        if n<3 or n>cap: continue
        if add:
            if count<2 or float(np.median(dist[sl][hit]))>8: continue
            if votes_up+n<=cap:
                stable[sl][hit]=True; votes_up+=n
        else:
            if count>1: continue
            if votes_down+n<=cap:
                stable[sl][hit]=False; votes_down+=n
        # Local log ratio against adjacent voxels outside every prediction.
        # Additive global log-gain cancels in quantile differences.
        ext=tuple(slice(max(0,s.start-3),min(v,s.stop+3)) for s,v in zip(sl,base.shape))
        patch=(labels[ext]==ix)
        near=ndi.distance_transform_edt(~patch,sampling=spacing)<=7
        bg=near&~patch&(support[ext]==0)&valid[ext]
        xx=e[ext][patch&valid[ext]]
        yy=e[ext][bg]
        if len(xx)<max(3,n//2) or len(yy)<16: continue
        q25,q50,q90=np.quantile(yy,[.25,.5,.9])
        if add and np.quantile(xx,.25)>q90 and fused_up+n<=cap:
            fusion[sl][hit]=True; fused_up+=n
        elif not add and np.quantile(xx,.75)<=q50 and fused_down+n<=cap:
            fusion[sl][hit]=False; fused_down+=n
    return dict(**extra,local_vote=stable,local_rank=fusion),labels,core
