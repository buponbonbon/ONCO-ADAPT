import math,json,hashlib,zipfile,io,time,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import shift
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
C=(48,128,128);N=(32,96,96);V=(64,160,160)
def resize(a,s):
 t=torch.from_numpy(np.asarray(a,dtype=np.float32));scalar=t.ndim==3
 if scalar:t=t[None]
 o=F.interpolate(t[None],size=s,mode='trilinear',align_corners=False)[0].numpy();return o[0] if scalar else o
def ch(p,e,a):
 p=np.maximum(p,0);e=np.maximum(e,0);d=e-p;return np.stack([np.clip(p/a,0,6),np.clip(e/a,0,8),np.clip(d/a,-2,6),np.clip(d/(p+.05*a),-1,5)]).astype('float32')
def nnmap(m,center):return m[np.ix_(*[np.minimum(((np.arange(n)+(.5 if center else 0))*c/n).astype(int),c-1) for n,c in zip(V,C)])]
def dice(m,y):return float(2*np.count_nonzero(m&y)/max(1,m.sum()+y.sum()))
def phantom(i):
 rng=np.random.default_rng(20160+i);z,y,x=np.meshgrid(*[(np.arange(n,dtype='float32')-(n-1)/2)*s for n,s in zip(V,(1.875,1.2,1.2))],indexing='ij',sparse=True);body=(z/42)**2+((y+8)/58)**2+(x/66)**2<=1;tex=1+.28*np.sin(x*.14)*np.cos(y*.12)+.22*np.cos(z*.18+y*.08)+.18*np.sin((x-y)*.1);p=np.where(body,100*tex,0);p=np.where((y>36)&(abs(x)<75)&(abs(z)<48),160,p).astype('float32');r=[3,5,8,11][i];cz,cy,cx=np.array([4,-12,18])+rng.uniform(-6,6,3);m=((z-cz)/r)**2+((y-cy)/r)**2+((x-cx)/r)**2<=1;e=p+m.astype('float32')*150
 return p,e.astype('float32'),m
@torch.inference_mode()
def pred(models,x):return np.mean([torch.sigmoid(m(torch.from_numpy(x[None])))[0,0].numpy() for m in models],axis=0)
def run(weights,policy,out):
 torch.set_num_threads(4);start=time.monotonic();models=[];meta=[]
 with zipfile.ZipFile(weights) as z:
  expected=dict((n,h) for h,n in (l.split() for l in z.read('SHA256SUMS.txt').decode().splitlines() if l.strip()))
  for name,h in expected.items():
   raw=z.read(name);assert hashlib.sha256(raw).hexdigest()==h;ck=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu');m=Net(ck['in_channels'],ck['base_ch']);m.load_state_dict(ck['state_dict'],strict=True);m.eval();meta.append(dict(name=name,sha256=h,grid=list(ck['net_grid_dhw']),params=sum(p.numel() for p in m.parameters())))
   if name.startswith('S3'):models.append(m)
 assert len(models)==3 and len(meta)==6
 pol=json.loads(Path(policy).read_bytes());assert hashlib.sha256(Path(policy).read_bytes()).hexdigest()=='fac253f2a0ed190e90351da326006d3107dc599871d3f9d624a615fec28e933b'
 rng=np.random.default_rng(42);p=rng.uniform(.1,10,(1000,8));e=rng.uniform(.1,15,(1000,8));w=rng.dirichlet(np.ones(8),1000);d=p+.05*.7;pe=(e-p)/d;err=np.max(np.abs(np.sum(w*(e-p),1)/np.sum(w*d,1)-np.sum(w*d*pe,1)/np.sum(w*d,1)));rows=[]
 print('Loaded 6 models strictly. Ratio identity error',err,flush=True)
 for i in range(4):
  pre,early,y=phantom(i)
  for cond in ['clean','corrupt']:
   en=early if cond=='clean' else .75*shift(early,(0,2/1.2,0),order=1,mode='constant',prefilter=False);p0,p1=resize(pre,C),resize(en,C);a=float(np.percentile(p0[p0>0],75));xx=resize(ch(p0,p1,a),N);q0=pred(models,xx);cm=resize(q0,C)>=.5;co=ch(resize(p0,N),resize(p1,N),a);xd=xx.copy();xd[3]=co[3];qd=pred(models,xd);qe=pred(models,ch(resize(pre,N),resize(en,N),a));masks={'A':nnmap(cm,False),'B':nnmap(cm,True),'C':resize(q0,V)>=.5,'D':resize(qd,V)>=.5,'E':resize(qe,V)>=.5};row=dict(diameter_mm=[6,10,16,22][i],condition=cond,dice={k:dice(m,y) for k,m in masks.items()},pred_voxels={k:int(m.sum()) for k,m in masks.items()},truth_voxels=int(y.sum()),pe_l1=float(np.mean(abs(xx[3]-co[3]))));rows.append(row);print(json.dumps(row),flush=True)
 summary={}
 for c in ['clean','corrupt']:
  rr=[r for r in rows if r['condition']==c];summary[c]={k:float(np.mean([r['dice'][k] for r in rr])) for k in 'ABCDE'};summary[c]['D_vs_C_wins']=sum(r['dice']['D']>r['dice']['C']+1e-9 for r in rr)
 gate=summary['corrupt']['D']-summary['corrupt']['C']>=.02 and summary['clean']['D']-summary['clean']['C']>=-.01 and summary['corrupt']['D_vs_C_wins']>=3
 result=dict(status='EXPLORATORY_ONLY',models=meta,policy_keys=list(pol['guards']),ratio_identity_max_abs_error=float(err),rows=rows,summary=summary,diagnostic_gate_pass=bool(gate),elapsed_sec=time.monotonic()-start);Path(out).write_text(json.dumps(result,indent=2));print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
