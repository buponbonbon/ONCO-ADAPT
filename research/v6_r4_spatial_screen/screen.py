from pathlib import Path
import hashlib,io,json,zipfile,time
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
R=Path(__file__).resolve().parent; P=R.parent; C=P/'ONCO_V6_execution_R3'/'private_cache'; A=P/'onco_v6_ispy2_pilot.zip'; O=R/'private';O.mkdir(exist_ok=True)
torch.set_num_threads(3);G=(48,128,128); names=['B0','G','BCE','positive_weight','missed_weight']
def sha(b):return hashlib.sha256(b).hexdigest()
def write(n,x):(R/n).write_text(json.dumps(x,indent=2)+'\n')
def mask(z,r):
 assert r.split=='train';pid=str(r.patient_key);assert '/' not in pid and '\\' not in pid and '..' not in pid
 with np.load(io.BytesIO(z.read(f'data/v4_references/ispy2/{pid}.npz')),allow_pickle=False) as a:
  y=a['mask_ref'];assert y.shape==G and np.all((y==0)|(y==1));return y.astype(bool)
def features(i):
 with np.load(C/f'{i:02d}.npz',allow_pickle=False) as d:
  b=d['b'];g=d['g'];return np.stack([b[:,0],b[:,1],b[:,2],np.clip(b[:,4]/8,-4,4),np.clip(g/8,-4,4)]).reshape(5,*G).astype('f'),np.stack([b[:,4],g]).reshape(2,*G)
def main():
 t=time.monotonic();assert sha(A.read_bytes())=='425dcb43b04f8c138519846cb4b58900f7db9c0719de12bec51200aebf938b84'
 with zipfile.ZipFile(A) as z:
  d=pd.read_csv(io.BytesIO(z.read('splits/pilot_train_val.csv')));assert d.patient_key.nunique()==48 and d.split.value_counts().to_dict()=={'train':32,'val':16};rows=list(d.itertuples(index=False));order=sorted([i for i,r in enumerate(rows) if r.split=='train'],key=lambda i:sha(('R4-locked-'+str(rows[i].patient_key)).encode()));hold=order[:8];tr=order[8:];h=hashlib.sha256()
  for i in sorted(order):h.update((C/f'{i:02d}.npz').read_bytes())
  write('cache.json',{'train_feature_digest':h.hexdigest(),'n':32,'prior_freeze':json.loads((C.parent/'prediction_freeze.json').read_text())['prediction_sha256']})
  torch.manual_seed(6404);models=[nn.Sequential(nn.Conv3d(5,8,3),nn.ReLU(),nn.Conv3d(8,8,3),nn.ReLU(),nn.Conv3d(8,1,1)) for _ in range(3)];[m.load_state_dict(models[0].state_dict()) for m in models[1:]];opts=[torch.optim.Adam(m.parameters(),lr=.002) for m in models];rng=np.random.default_rng(6404)
  for ep in range(3):
   for i in rng.permutation(tr):
    x,b=features(i);y=mask(z,rows[i]);miss=y&~np.any(b>=0,axis=0);pos=np.flatnonzero(y);neg=np.flatnonzero(~y);ms=np.flatnonzero(miss);k=len(neg)//100;hard=neg[np.argpartition(np.max(b,axis=0).ravel()[neg],-k)[-k:]];ids=np.r_[rng.choice(pos,64),rng.choice(ms if len(ms) else pos,64),rng.choice(hard,128),rng.choice(neg,128,replace=False)];rng.shuffle(ids);pad=np.pad(x,((0,0),(2,2),(2,2),(2,2)));patch=np.stack([pad[:,a:a+5,b_:b_+5,c:c+5] for a,b_,c in zip(*np.unravel_index(ids,G))]);yy=torch.from_numpy(y.ravel()[ids].astype('f'));mm=torch.from_numpy(miss.ravel()[ids].astype('f'))
    for j in range(0,len(ids),128):
     xt=torch.from_numpy(patch[j:j+128]);yt=yy[j:j+128];mt=mm[j:j+128]
     for a,(m,opt) in enumerate(zip(models,opts)):
      opt.zero_grad();p=m(xt).reshape(-1);w=torch.ones_like(yt) if a==0 else 1+yt if a==1 else 1+2*mt;loss=(F.binary_cross_entropy_with_logits(p,yt,reduction='none')*w).sum()/w.sum();loss.backward();opt.step()
   print('epoch',ep+1,round(time.monotonic()-t,1),flush=True)
  hh=hashlib.sha256();mh=[]
  for m in models:
   m.eval();mh.append(sha(b''.join(v.detach().numpy().tobytes() for v in m.state_dict().values())))
  with torch.inference_mode():
   for j,i in enumerate(hold):
    x,b=features(i);xt=F.pad(torch.from_numpy(x[None]),(2,2,2,2,2,2));s=np.stack([*b,*[np.concatenate([m(xt[:,:,k:min(k+8,48)+4])[0,0].numpy() for k in range(0,48,8)]) for m in models]]);assert s.shape==(5,*G) and np.isfinite(s).all();hh.update(s.tobytes());np.save(O/f'{j}.npy',s);print('pred',j+1,flush=True)
  write('freeze.json',{'prediction_sha256':hh.hexdigest(),'model_sha256':mh,'protocol_sha256':sha((R/'protocol.md').read_bytes()),'code_sha256':sha(Path(__file__).read_bytes()),'parameters_per_head':sum(p.numel() for p in models[0].parameters())});s=np.stack([np.load(O/f'{j}.npy') for j in range(8)]);assert sha(s.tobytes())==hh.hexdigest();y=np.stack([mask(z,rows[i]) for i in hold]);miss=y&~((s[:,0]>=0)|(s[:,1]>=0));ax=(1,2,3);ts=y.sum(ax);den=miss.sum(ax);valid=den>0;fp=int(((s[:,0]>=0)&~y).sum());res={};vec={}
  def metric(q):
   tp=(q&y).sum(ax);f=(q&~y).sum(ax);dice=2*tp/np.maximum(1,ts+tp+f);rec=(q&miss).sum(ax)/np.maximum(1,den);return {'dice':float(dice.mean()),'outside_recall':float(rec[valid].mean()),'fp':int(f.sum())},dice
  for j,n in enumerate(names):
   a=s[:,j];neg=a[~y];th=float(np.partition(neg,len(neg)-fp)[len(neg)-fp]) if fp else float(np.nextafter(neg.max(),np.float32(np.inf)));m,v=metric(a>=th);f,_=metric(a>=0);res[n]={'matched':m,'fixed_uncalibrated':f,'GT_only_threshold':th};vec[n]=v
  cand=res[names[-1]]['matched'];other=names[:-1];best=max(other,key=lambda n:res[n]['matched']['dice']);dr=cand['outside_recall']-max(res[n]['matched']['outside_recall'] for n in other);dv=vec[names[-1]]-vec[best];w=int((dv>1e-9).sum());l=int((dv< -1e-9).sum());gates={'recall_gain':dr>=.10,'dice_NI':float(dv.mean())>=-.01,'wins_minus_losses':w-l>=3,'matched_fp':all(abs(v['matched']['fp']-fp)<=max(1,.01*fp) for v in res.values())};write('results.json',{'status':'PASS_SCREEN_ONLY' if all(gates.values()) else 'FAIL_SCREEN','n_fit':24,'n_screen':8,'n_missed':int(valid.sum()),'fp_budget':fp,'results':res,'recall_gain':dr,'dice_gain':float(dv.mean()),'best_dice_control':best,'wins':w,'losses':l,'gates':gates,'seconds':time.monotonic()-t});print((R/'results.json').read_text())
if __name__=='__main__':main()
