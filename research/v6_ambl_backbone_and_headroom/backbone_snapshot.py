"""Frozen S3 architecture snapshot (no weights included)."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
class Block(nn.Module):
 def __init__(self,a,b,p=.1):
  super().__init__();g=math.gcd(4,b);self.conv1=nn.Conv3d(a,b,3,padding=1,bias=False);self.gn1=nn.GroupNorm(g,b);self.conv2=nn.Conv3d(b,b,3,padding=1,bias=False);self.gn2=nn.GroupNorm(g,b);self.drop=nn.Dropout3d(p) if p else nn.Identity();self.skip=nn.Conv3d(a,b,1,bias=False) if a!=b else nn.Identity()
 def forward(self,x):return F.silu(self.gn2(self.conv2(self.drop(F.silu(self.gn1(self.conv1(x))))))+self.skip(x))
class Bottleneck(nn.Module):
 def __init__(self,c):
  super().__init__();h=c//2;self.b1=nn.Sequential(nn.Conv3d(c,h,3,padding=1,bias=False),nn.GroupNorm(min(4,h),h),nn.SiLU());self.b2=nn.Sequential(nn.Conv3d(c,c-h,3,padding=2,dilation=2,bias=False),nn.GroupNorm(min(4,c-h),c-h),nn.SiLU());self.fuse=nn.Sequential(nn.Dropout3d(.1),nn.Conv3d(c,c,1,bias=False),nn.GroupNorm(min(4,c),c))
 def forward(self,x):return F.silu(x+self.fuse(torch.cat([self.b1(x),self.b2(x)],1)))
class Net(nn.Module):
 def __init__(self,k,b):
  super().__init__();a,b,c,d=[b*i for i in (1,2,4,8)];self.enc1=Block(k,a,0);self.enc2=Block(a,b,.05);self.enc3=Block(b,c);self.bot=nn.Sequential(Block(c,d),Bottleneck(d));self.up3=nn.ConvTranspose3d(d,c,2,2);self.dec3=Block(2*c,c);self.up2=nn.ConvTranspose3d(c,b,2,2);self.dec2=Block(2*b,b,.05);self.up1=nn.ConvTranspose3d(b,a,2,2);self.dec1=Block(2*a,a,0);self.head=nn.Conv3d(a,1,1);self.pool=nn.MaxPool3d(2,2)
 def forward(self,x):
  a=self.enc1(x);b=self.enc2(self.pool(a));c=self.enc3(self.pool(b));d=self.bot(self.pool(c));e=self.dec3(torch.cat([self.up3(d),c],1));f=self.dec2(torch.cat([self.up2(e),b],1));return self.head(self.dec1(torch.cat([self.up1(f),a],1)))
def resize(a,s):
 t=torch.from_numpy(np.asarray(a,dtype=np.float32));scalar=t.ndim==3
 if scalar:t=t[None]
 o=F.interpolate(t[None],size=s,mode='trilinear',align_corners=False)[0].numpy();return o[0] if scalar else o
def ch(p,e,a):
 p=np.maximum(p,0);e=np.maximum(e,0);d=e-p;return np.stack([np.clip(p/a,0,6),np.clip(e/a,0,8),np.clip(d/a,-2,6),np.clip(d/(p+.05*a),-1,5)]).astype('float32')
