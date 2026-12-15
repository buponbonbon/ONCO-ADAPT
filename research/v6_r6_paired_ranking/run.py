import hashlib,io,json,time,zipfile,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import shift
from scipy.stats import beta
from backbone_snapshot import Net,ch
R=Path(__file__).resolve().parent; A=R.parent/'onco_v6_ispy2_pilot.zip'; O=Path('/tmp/onco_r6_private'); O.mkdir(exist_ok=True)
sha=lambda b:hashlib.sha256(b).hexdigest(); G=(24,64,64); H=(48,128,128); torch.set_num_threads(3)
N=['frozen','supervised','consistency','paired_worst_rank']
def write(n,x):(R/n).write_text(json.dumps(x,indent=2)+'\n')
def coarse(a):return a.reshape(24,2,64,2,64,2).mean((1,3,5)).astype('f')
def rows(z):
 d=pd.read_csv(io.BytesIO(z.read('splits/pilot_train_val.csv')));assert d.patient_key.nunique()==48 and d.split.value_counts().to_dict()=={'train':32,'val':16};return list(d.itertuples(index=False))
def mask(z,pid):
 assert '/' not in pid and '\\' not in pid and '..' not in pid
 with np.load(io.BytesIO(z.read(f'data/v4_references/ispy2/{pid}.npz')),allow_pickle=False) as d:
  y=d['mask_ref'];assert y.shape==H and np.all((y==0)|(y==1));return y.astype(bool)
def backbone():
 with zipfile.ZipFile(R.parent/'onco_adapt_v5_frozen_checkpoints.zip') as z:
  raw=z.read('S3_3d_gaininv_seed17.pt');assert sha(raw)=='6a44952371462359abe5e9263c3d7316974c4fed87641a25f6f825c3650061f4';ck=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu');m=Net(ck['in_channels'],ck['base_ch']);m.load_state_dict(ck['state_dict'],strict=True);return m.eval()
def views(p,e,cond,m):
 a=float(np.percentile(p[p>0],75));out=[]
 with torch.inference_mode():
  for g,d in cond:
   en=shift(e,(0,d,0),order=1,mode='constant',prefilter=False)*g if d else e*g;x=torch.from_numpy(ch(p,en,a)[None]);v=[];h=m.dec1.register_forward_hook(lambda _,i,o:v.append(o.detach().numpy().copy()));m(x);h.remove();out.append(v[0][0])
 return np.stack(out)
def cache():
 m=backbone();rng=np.random.default_rng(6606);w=m.head.weight.detach().numpy().reshape(-1);b=float(m.head.bias.detach()[0]);X=[];Y=[]
 with zipfile.ZipFile(A) as z:
  for i,r in enumerate(rows(z)):
   pid=str(r.patient_key)
   with np.load(io.BytesIO(z.read(f'data/v4_early_only/ispy2/{pid}.npz')),allow_pickle=False) as d:p,e=map(coarse,[d['pre'],d['early']])
   cond=[(1.,0),(.7,-1) if i%2==0 else (1.3,1)] if r.split=='train' else [(1.,0),(1.3,0),(1.,1),(1.3,1)]
   v=views(p,e,cond,m);assert np.isfinite(v).all()
   if r.split=='train':
    y=coarse(mask(z,pid))>0;pos=np.flatnonzero(y);neg=np.flatnonzero(~y);f=v.reshape(2,8,-1).transpose(0,2,1);s=(f@w+b).max(0);k=max(1,len(neg)//100);hard=neg[np.argpartition(s[neg],-k)[-k:]];idx=np.r_[rng.choice(pos,512),rng.choice(neg,512),rng.choice(hard,512)];X.append(f[:,idx]);Y.append(np.r_[np.ones(512),np.zeros(1024)])
   else:np.save(O/f'val{i}.npy',v)
   print('cache',i+1,flush=True)
 np.savez(O/'train.npz',x=np.stack(X),y=np.stack(Y),w=w,b=b);write('cache.json',{'train_cache_sha256':sha((O/'train.npz').read_bytes()),'n_train':32,'n_val':16,'val_feature_sha256':sha(b''.join(p.read_bytes() for p in sorted(O.glob('val*.npy'))))})
def fit():
 d=np.load(O/'train.npz',allow_pickle=False);x=torch.from_numpy(d['x']);y=torch.from_numpy(d['y']).float();w=torch.from_numpy(d['w']);b=float(d['b']);heads=[nn.Linear(8,1) for _ in N]
 for h in heads:
  with torch.no_grad():h.weight.copy_(w[None]);h.bias.fill_(b)
 opts=[torch.optim.Adam(h.parameters(),lr=.005) for h in heads[1:]];yy=y[:,None,:].expand(-1,2,-1);ww=torch.where(yy>0,2.,1.)
 for step in range(100):
  for j,(h,o) in enumerate(zip(heads[1:],opts),1):
   o.zero_grad();l=h(x).squeeze(-1);loss=(F.binary_cross_entropy_with_logits(l,yy,reduction='none')*ww).mean()
   if j==2:loss=loss+.5*(l[:,0].sigmoid()-l[:,1].sigmoid()).square().mean()
   if j==3:loss=loss+.5*F.softplus(-(l[:,:,:512]-l[:,:,1024:]).min(1).values).mean()
   loss.backward();o.step()
  if step%25==24:print('step',step+1,flush=True)
 torch.save([h.state_dict() for h in heads],O/'heads.pt')
 hsh=hashlib.sha256()
 with zipfile.ZipFile(A) as z,torch.inference_mode():
  for i,r in enumerate(rows(z)):
   if r.split!='val':continue
   v=torch.from_numpy(np.load(O/f'val{i}.npy',allow_pickle=False)).permute(0,2,3,4,1);s=np.stack([F.interpolate(h(v).permute(0,4,1,2,3),size=H,mode='trilinear',align_corners=False)[:,0].numpy() for h in heads]);assert np.isfinite(s).all();hsh.update(s.tobytes());np.save(O/f'pred{i}.npy',s)
 write('freeze.json',{'prediction_sha256':hsh.hexdigest(),'weights_sha256':sha((O/'heads.pt').read_bytes()),'code_sha256':sha(Path(__file__).read_bytes()),'protocol_sha256':sha((R/'protocol.md').read_bytes()),'snapshot_sha256':sha((R/'backbone_snapshot.py').read_bytes())})
def evaluate():
 f=json.loads((R/'freeze.json').read_text());assert f['code_sha256']==sha(Path(__file__).read_bytes()) and f['protocol_sha256']==sha((R/'protocol.md').read_bytes());hs=hashlib.sha256();D=[];FP=[];miss=[];scores=[];ys=[]
 with zipfile.ZipFile(A) as z:
  for i,r in enumerate(rows(z)):
   if r.split!='val':continue
   s=np.load(O/f'pred{i}.npy',allow_pickle=False);hs.update(s.tobytes());scores.append(s[:,1:]);y=mask(z,str(r.patient_key));ys.append(y);q=s>=0;tp=np.count_nonzero(q&y,axis=(2,3,4));fp=np.count_nonzero(q&~y,axis=(2,3,4));D.append(2*tp/np.maximum(1,y.sum()+tp+fp));FP.append(fp);miss.append(y&~q[:3,1:].any(0))
 assert hs.hexdigest()==f['prediction_sha256'];d=np.array(D);fp=np.array(FP);rng=np.random.default_rng(6607);ix=rng.integers(16,size=(10000,16));ci=lambda v:np.percentile(v[ix].mean(1),[2.5,97.5]).tolist();results={n:{'clean':float(d[:,j,0].mean()),'stress':float(d[:,j,1:].mean()),'motion':float(d[:,j,2].mean()),'mean_fp':float(fp[:,j].mean())} for j,n in enumerate(N)};gates={};contr={}
 for j,n in enumerate(N[:-1]):
  for k,v,m in [('stress',(d[:,3,1:]-d[:,j,1:]).mean(1),.02),('motion',d[:,3,2]-d[:,j,2],.03),('clean',d[:,3,0]-d[:,j,0],-.02)]:
   c=ci(v);contr[n+'_'+k]={'delta':float(v.mean()),'ci':c};gates[n+'_'+k]=bool(c[0]>m if k=='clean' else v.mean()>=m and c[0]>0)
 harm=int(((d[:,3]-d[:,0])<-.02).any(1).sum());upper=float(beta.ppf(.95,harm+1,16-harm)) if harm<16 else 1.;gates['harm']=upper<=.10;sev=(d[:,0]<.5).sum(1);delta=sev-(d[:,3]<.5).sum(1);rel=float(delta.sum()/max(1,sev.sum()));gates['severe']=rel>=.2 and ci(delta)[0]>0;fpc=ci((fp[:,3]-fp[:,0]).mean(1));gates['fp_safety']=fpc[1]<=.1*fp[:,0].mean()
 # matched FP diagnostic, memory bounded per arm
 yy=np.broadcast_to(np.stack(ys)[:,None],(16,3,*H));mm=np.stack(miss);valid=mm.sum((2,3,4))>0;budget=int(fp[:,0,1:].sum());rec={}
 for j,n in enumerate(N):
  a=np.stack([s[j] for s in scores]);neg=a[~yy];th=np.partition(neg,len(neg)-budget)[len(neg)-budget] if budget else np.nextafter(neg.max(),np.float32(np.inf));p=a>=th;rec[n]={'recall':float(((p&mm).sum((2,3,4))/np.maximum(1,mm.sum((2,3,4))))[valid].mean()),'fp':int((p&~yy).sum())};del a,neg,p
 gates['outside']=rec[N[-1]]['recall']-max(rec[n]['recall'] for n in N[:-1])>=.10;gates['fp_match']=all(abs(v['fp']-budget)<=max(1,.01*budget) for v in rec.values());write('results.json',{'status':'PASS_SCREEN_ONLY' if all(gates.values()) else 'FAIL_SCREEN','results':results,'contrasts':contr,'matched_fp_budget':budget,'outside_recall':rec,'harm':harm,'harm_upper95':upper,'severe_relative_reduction':rel,'fp_delta_ci':fpc,'gates':gates});print((R/'results.json').read_text())
if __name__=='__main__':
 assert sha(A.read_bytes())=='425dcb43b04f8c138519846cb4b58900f7db9c0719de12bec51200aebf938b84';{'cache':cache,'fit':fit,'eval':evaluate}[sys.argv[1]]()
