"""Prototype for patient-level paired-contrast MRI audit; not for clinical use."""
from dataclasses import dataclass
import math
import numpy as np


def _square(x):
    x = np.asarray(x, dtype=float)
    if x.ndim < 2 or x.shape[-2] != x.shape[-1] or x.shape[-1] < 2:
        raise ValueError("expected square action matrices")
    return x


def close_bounds(upper):
    """U[a,b] bounds u_b-u_a; shortest-path closure and feasibility flag.

    A negative cycle implies an empty confidence set. Missing edges are +inf.
    This pure function never alters input.
    """
    u = _square(upper).copy()
    if np.any(np.isnan(u)) or np.any(np.isneginf(u)):
        raise ValueError("invalid upper bounds")
    idx = np.arange(u.shape[-1])
    u[..., idx, idx] = np.minimum(0.,u[..., idx, idx])
    for k in idx:
        u = np.minimum(u, u[..., :, k:k+1] + u[..., k:k+1, :])
    ok = np.all(np.diagonal(u, axis1=-2, axis2=-1) >= -1e-10, axis=-1)
    return u, ok


def worst_model_regret(upper):
    """Maximum u_b-u_a over b and all feasible utility vectors after closure."""
    u, ok = close_bounds(upper)
    return np.where(ok[...,None], np.max(u,axis=-1),np.inf)


@dataclass(frozen=True)
class ContrastGuard:
    """Edge scales/topology fixed before independent calibration.

    A calibration row is one patient, including the entire fixed condition
    schedule. Nuisance/augmentation rows must not be supplied as patients.
    Identity and B7 anchor are valid utility-table columns, not patient labels.
    """
    q: float
    weights: np.ndarray
    alpha: float
    edge_mask: np.ndarray

    @classmethod
    def fit(cls, predictions, utilities, weights, alpha=.10, mask=None):
        p = _square(predictions)
        y = np.asarray(utilities,dtype=float)
        if p.ndim != 4 or y.shape != p.shape[:-1] or not len(y) or not p.shape[1]:
            raise ValueError("expected [patient, condition, action, action] and matching utilities")
        if not 0. < alpha < 1. or not np.all(np.isfinite(y)):
            raise ValueError("invalid alpha or utility")
        k = p.shape[-1]
        w = _square(weights).copy()
        m = ~np.eye(k,dtype=bool) if mask is None else np.array(mask,dtype=bool,copy=True)
        if w.shape != (k,k) or m.shape != (k,k) or np.any(np.diag(m)) or not m.any():
            raise ValueError("invalid edges")
        if not np.isfinite(w[m]).all() or not np.all(w[m]>0) or not np.isfinite(p[...,m]).all():
            raise ValueError("missing active contrasts or invalid scales; do not drop patients")
        delta = y[...,None,:]-y[...,:,None]
        patient_score = np.max((delta[...,m]-p[...,m])/w[m],axis=(1,2))
        rank = math.ceil((len(y)+1)*(1-alpha))
        q = max(0., float(np.partition(patient_score,rank-1)[rank-1])) if rank<=len(y) else math.inf
        w.setflags(write=False); m.setflags(write=False)
        return cls(q,w,alpha,m)

    def bounds(self, predictions, closure=True):
        p = _square(predictions)
        if p.shape[-2:] != self.weights.shape or not np.isfinite(p[...,self.edge_mask]).all():
            raise ValueError("missing active contrast")
        u = np.full(p.shape,np.inf)
        u[...,self.edge_mask] = p[...,self.edge_mask] + self.q*self.weights[self.edge_mask]
        idx = np.arange(p.shape[-1])
        u[...,idx,idx] = 0.
        return close_bounds(u) if closure else (u, close_bounds(u)[1])

    def select(self, predictions, identity=0, baseline=4, max_loss_identity=.02,
               max_loss_baseline=.01, closure=True, eligible=None):
        """Switch only when BOTH anchors are certified; otherwise return identity.

        The identity fallback is safe relative to itself. It has NO promised
        comparison to the second anchor. 'switched' reports certificate status.
        """
        u, ok = self.bounds(predictions, closure)
        if identity==baseline or not 0<=identity<len(self.weights) or not 0<=baseline<len(self.weights):
            raise ValueError("invalid anchors")
        if not (0<=max_loss_identity<np.inf and 0<=max_loss_baseline<np.inf):
            raise ValueError("invalid margin")
        score = np.asarray(-u[..., :, identity])
        safe = ok[...,None] & (u[..., :, identity]<=max_loss_identity) & (u[..., :, baseline]<=max_loss_baseline)
        safe[..., identity] = False
        if eligible is not None:
            safe &= np.broadcast_to(np.asarray(eligible,dtype=bool),safe.shape)
        idx=np.argmax(np.where(safe,score,-np.inf),axis=-1)
        switched=np.any(safe,axis=-1)
        return np.where(switched,idx,identity), switched
