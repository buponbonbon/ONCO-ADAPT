"""Experimental same-pair residual registration. Not clinical software."""
import numpy as np
from scipy import ndimage as nd

def warp(image, field_mm, sp):
    coords=np.indices(image.shape,dtype=np.float32)
    for j in range(3): coords[j]+=field_mm[...,j]/sp[j]
    return nd.map_coordinates(image,coords,order=1,mode='constant',cval=0,prefilter=False)

def nuisance(early,sp):
    # Synthetic smoothly varying pull field; original pre/reference never moved.
    z,y,x=np.indices(early.shape,dtype=np.float32)
    zz=(z-(early.shape[0]-1)/2)*sp[0]
    yy=(y-(early.shape[1]-1)/2)*sp[1]
    xx=(x-(early.shape[2]-1)/2)*sp[2]
    field=np.stack([.8*np.sin(xx/23)*np.cos(yy/32),
                    1.2*np.sin(zz/21)*np.cos(xx/28),
                    3.5*np.tanh(yy/30)*np.cos(zz/55)],axis=-1)
    return warp(early,field,sp), field

def _norm(d):
    return np.linalg.norm(d,axis=-1)

def correction(pre,early,sp,mode):
    if mode not in ('symmetric','one_sided','validated'): raise ValueError(mode)
    pre=np.asarray(pre,dtype=np.float32)
    early=np.asarray(early,dtype=np.float32)
    ref=pre[pre>0]
    if not ref.size: return early,np.zeros(pre.shape+(3,),dtype=np.float32),0.
    floor=max(float(np.quantile(ref,.50))*.09,1e-6)
    valid=(pre>floor)&(early>floor)&np.isfinite(pre)&np.isfinite(early)
    ap=np.log(np.maximum(pre,floor)); ae=np.log(np.maximum(early,floor))
    p=nd.gaussian_filter(ap,np.maximum(1.4/np.asarray(sp),.25))
    g=np.stack(np.gradient(p,*sp),axis=-1)
    r=np.clip(ae-ap,-1.5,1.5)
    rms=np.sqrt(np.sum(g*g,axis=-1))
    structural=(np.minimum(1.,rms/.035)).astype(np.float32)
    weight=valid.astype(np.float32)*structural
    if mode=='symmetric':
        weight*=np.minimum(1.,.12/(np.abs(r)+1e-5))
    else:
        # Standard robust treatment of negative outliers, stronger downweighting of
        # positive residuals under a soft one-sided enhancement model.
        weight*=np.minimum(1.,.12/(np.abs(r)+1e-5))*np.exp(-np.maximum(r-.035,0.)/.10)
    if mode=='validated':
        iz,iy,ix=np.ogrid[:pre.shape[0],:pre.shape[1],:pre.shape[2]]
        fold=((iz//2+iy//3+ix//3)%2)==0
        weight*=fold
    sig=np.maximum(9.0/np.asarray(sp),.65)
    def filt(x): return nd.gaussian_filter(x,sig,mode='constant')
    w=filt(weight)
    def avg(x): return filt(weight*x)/np.maximum(w,1e-5)
    gc=np.stack([avg(g[...,j]) for j in range(3)],axis=-1)
    rc=avg(r)
    a=np.zeros(pre.shape+(3,3),dtype=np.float32)
    b=np.zeros(pre.shape+(3,),dtype=np.float32)
    for j in range(3):
        b[...,j]=-(avg(g[...,j]*r)-gc[...,j]*rc)
        for k in range(j,3):
            a[...,j,k]=a[...,k,j]=avg(g[...,j]*g[...,k])-gc[...,j]*gc[...,k]
    lam=(np.trace(a,axis1=-1,axis2=-2)*.08+.00008).astype(np.float32)
    for j in range(3): a[...,j,j]+=lam
    q=np.minimum(1.,np.maximum(0.,(w-.035)/.10))*valid
    d=np.linalg.solve(a,b[...,None])[...,0]
    d*=q[...,None]*np.minimum(1.,2.5/np.maximum(_norm(d),1e-6))[...,None]
    if mode=='validated':
        # Spatial check, not an iid significance test or a safety certificate.
        candidate=warp(early,d,sp)
        new_r=np.log(np.maximum(candidate,floor))-ap
        val=(~fold)&valid
        pen=lambda x: np.minimum(np.maximum(-x-.025,0.),.25)
        gain=filt((pen(r)-pen(new_r))*val)
        possible=filt(pen(r)*val)
        support=np.clip((gain/np.maximum(possible,1e-4)-.01)/.08,0.,1.)
        d*=support[...,None]
    out=warp(early,d,sp)
    active=float(np.count_nonzero((_norm(d)>.15)&valid)/max(1,int(valid.sum())))
    return out,d,active
