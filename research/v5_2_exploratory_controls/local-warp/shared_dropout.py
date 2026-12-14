"""Exploratory common-random-number control, not used in primary scout."""
from contextlib import contextmanager
from types import MethodType
import torch

def _draw(m,x):
    if not m.training or m.p==0: return x
    if not 0<m.p<1 or m.inplace or x.ndim!=5:
        raise ValueError('Supports only the pinned non-inplace 3D dropout implementation')
    keep = 1 - m.p
    z=torch.rand((1,x.shape[1],1,1,1),device=x.device)<keep
    return x*z.to(dtype=x.dtype)/keep

@contextmanager
def shared_dropout(models):
    mods=[]
    try:
        for model in models:
            for m in model.modules():
                if isinstance(m,torch.nn.Dropout3d):
                    prev=m.__dict__.get('forward',None)
                    mods.append((m,prev))
                    m.forward=MethodType(_draw,m)
                elif isinstance(m,(torch.nn.Dropout,torch.nn.Dropout2d)):
                    raise TypeError('Unsupported dropout type in pinned model')
        yield
    finally:
        for m,prev in mods:
            if prev is None: del m.forward
            else: m.forward=prev
