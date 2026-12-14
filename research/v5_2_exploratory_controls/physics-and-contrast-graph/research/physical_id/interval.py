"""Exact patch-scale partial identification under bounded contaminated anchors.

Research only: two coregistered log-ratio phases; no scanner/clinical use.
"""
from itertools import combinations
import numpy as np

def merge(spans, atol=1e-12):
    out=[]
    for lo,hi in sorted(spans):
        if hi<lo-atol:continue
        hi=max(lo,hi)
        if out and lo<=out[-1][1]+atol:
            out[-1]=(out[-1][0],max(hi,out[-1][1]))
        else:out.append((lo,hi))
    return tuple(out)

def identified(y, radii, coords, target, target_observed, lip, k, *, pairwise=True):
    """Union for target enhancement from all >=m-k joint feasible anchors.

    Field is unknown gain plus Lipschitz bias. For clean anchor i, field_i
    lies in [y_i-radii_i,y_i+radii_i]. Outliers are unrestricted.
    Target observation is treated as exact; widen by known target-error bound
    externally, or explicitly state that no such noise guarantee is made.
    """
    y=np.asarray(y,dtype=float);r=np.broadcast_to(np.asarray(radii,dtype=float),y.shape)
    x=np.asarray(coords,dtype=float);t=np.asarray(target,dtype=float)
    m=len(y)
    if y.ndim!=1 or x.ndim!=2 or x.shape[0]!=m or t.shape!=(x.shape[1],) or not 0<=k<m:
        raise ValueError("inconsistent anchors/target")
    if m>22:raise ValueError("exact enumeration is scoped to <=22 predesignated patches")
    if not all(np.isfinite(z).all() for z in (x,t,y,r)) or not np.isfinite([target_observed,lip]).all() or lip<0 or np.any(r<0):
        raise ValueError("invalid measurement or bound")
    lo=y-r;hi=y+r
    distances=np.linalg.norm(x[:,None,:]-x[None,:,:],axis=-1)
    compatible=(lo[:,None]-hi[None,:]<=lip*distances+1e-12)
    td=lip*np.linalg.norm(x-t,axis=-1)
    lower=lo-td;upper=hi+td
    spans=[]
    # Any feasible larger clean subset contains one of size exactly m-k.
    for idx in combinations(range(m),m-k):
        if pairwise and not compatible[np.ix_(idx,idx)].all():continue
        a=float(max(lower[j] for j in idx));b=float(min(upper[j] for j in idx))
        if a<=b+1e-12:spans.append((target_observed-b,target_observed-a))
    return merge(spans)

def guaranteed_action(intervals, benchmark_threshold):
    """Illustrative benchmark action: only high/low if all values agree."""
    if not intervals:return "inconsistent"
    if intervals[0][0]>benchmark_threshold:return "above"
    if intervals[-1][1]<benchmark_threshold:return "below"
    return "unidentified"

def _antichain_width(order):
    """Dilworth w = n - maximum bipartite matching of the strict order."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    n=order.shape[0]
    if not n:return 0
    m=maximum_bipartite_matching(csr_matrix(order),perm_type='column')
    return n-int(np.count_nonzero(m>=0))

def identified_poly(y,radii,coords,target,obs,lip,k):
    """Exact candidate union by endpoint sweep + max antichain (no subset search).

    Strict arithmetic comparators define the model; at an IEEE rounding
    boundary this implementation is a floating-point research prototype.
    """
    y=np.asarray(y,dtype=float);r=np.broadcast_to(np.asarray(radii,dtype=float),y.shape)
    x=np.asarray(coords,dtype=float);t=np.asarray(target,dtype=float);n=len(y)
    if y.ndim!=1 or x.ndim!=2 or x.shape[0]!=n or t.shape!=(x.shape[1],) or not isinstance(k,(int,np.integer)) or not 0<=k<n:
        raise ValueError('invalid anchor array/budget')
    if not all(np.isfinite(z).all() for z in (x,t,y,r)) or not np.isfinite([obs,lip]).all() or lip<0 or np.any(r<0):
        raise ValueError('invalid bounds')
    lo=y-r; hi=y+r
    D=lip*np.linalg.norm(x[:,None,:]-x[None,:,:],axis=-1)
    # i<j iff the interval at j is necessarily greater than the interval at i
    # by more than Ld(i,j), i.e. the pair is incompatible.
    order=hi[:,None]+D<lo[None,:]
    dt=lip*np.linalg.norm(x-t,axis=-1)
    L=lo-dt; U=hi+dt
    ends=np.unique(np.r_[L,U])
    nxt=ends[1:]
    # Check endpoint membership separately; feasible values can be isolated.
    probes=witnesses=0;spans=[]
    def ok(a,b):
        nonlocal probes,witnesses
        probes+=1
        ids=np.flatnonzero((L<=a)&(U>=b))
        if len(ids)<n-k:return False
        witnesses+=1
        return _antichain_width(order[np.ix_(ids,ids)])>=n-k
    for a in ends:
        if ok(a,a):spans.append((obs-a,obs-a))
    for a,b in zip(ends,nxt):
        # Any active interval on the open cell must contain both boundaries.
        # Closed output contains the endpoints with the same witnessing subset.
        if ok(a,b):spans.append((obs-b,obs-a))
    return merge(spans,atol=0.)
