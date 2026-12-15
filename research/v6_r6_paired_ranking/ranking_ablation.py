import io,json,zipfile,hashlib
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from run import R,A,O,H,rows,mask,backbone,coarse,views,sha,write
from calibrate import T

def main():
 cache=json.loads((R/'cache.json').read_text());assert sha((O/'train.npz').read_bytes())==cache['train_cache_sha256'];d=np.load(O/'train.npz',allow_pickle=False);x=torch.from_numpy(d['x']);y=torch.from_numpy(d['y']).float();h=nn.Linear(8,1)
 with torch.no_grad():h.weight.copy_(torch.from_numpy(d['w'])[None]);h.bias.fill_(float(d['b']))
 opt=torch.optim.Adam(h.parameters(),lr=.005);yy=y[:,None,:].expand(-1,2,-1);ww=torch.where(yy>0,2.,1.)
 for step in range(100):
  opt.zero_grad();l=h(x).squeeze(-1);loss=(F.binary_cross_entropy_with_logits(l,yy,reduction='none')*ww).mean()+.5*F.softplus(-(l[:,:,:512]-l[:,:,1024:])).mean();loss.backward();opt.step()
 h.eval();m=backbone();curves=[];hh=hashlib.sha256();orig=json.loads((R/'freeze.json').read_text());c=json.loads((R/'calibration_freeze.json').read_text());t0=c['thresholds']['paired_worst_rank']
 with zipfile.ZipFile(A) as z,torch.inference_mode():
  for i,r in enumerate(rows(z)):
   if r.split!='train':continue
   pid=str(r.patient_key)
   with np.load(io.BytesIO(z.read(f'data/v4_early_only/ispy2/{pid}.npz')),allow_pickle=False) as a:p,e=map(coarse,[a['pre'],a['early']])
   v=torch.from_numpy(views(p,e,[(1.,0),(.7,-1) if i%2==0 else (1.3,1)],m)).permute(0,2,3,4,1);s=F.interpolate(h(v).permute(0,4,1,2,3),size=H,mode='trilinear',align_corners=False)[:,0].numpy();y=mask(z,pid);cur=[]
   for a in s:
    p=np.sort(a[y]);n=np.sort(a[~y]);tp=len(p)-np.searchsorted(p,T);fp=len(n)-np.searchsorted(n,T);cur.append(2*tp/np.maximum(1,len(p)+tp+fp))
   curves.append(np.mean(cur,0));print('train threshold',len(curves),flush=True)
  avg=np.mean(curves,0);th=float(T[len(T)-1-np.argmax(avg[::-1])]);
  for i,r in enumerate(rows(z)):
   if r.split!='val':continue
   v=torch.from_numpy(np.load(O/f'val{i}.npy',allow_pickle=False)).permute(0,2,3,4,1);s=F.interpolate(h(v).permute(0,4,1,2,3),size=H,mode='trilinear',align_corners=False)[:,0].numpy();assert np.isfinite(s).all();hh.update(s.tobytes());np.save(O/f'meanrank{i}.npy',s)
  write('ranking_freeze.json',{'prediction_sha256':hh.hexdigest(),'threshold':th,'train_mean_dice':float(avg.max()),'protocol_sha256':sha((R/'ranking_ablation_protocol.md').read_bytes()),'code_sha256':sha((R/'ranking_ablation.py').read_bytes()),'original_prediction_sha256':orig['prediction_sha256']})
  oldhash=hashlib.sha256();newhash=hashlib.sha256();dd=[];fp=[]
  for i,r in enumerate(rows(z)):
   if r.split!='val':continue
   o=np.load(O/f'pred{i}.npy',allow_pickle=False);s=np.load(O/f'meanrank{i}.npy',allow_pickle=False);oldhash.update(o.tobytes());newhash.update(s.tobytes());y=mask(z,str(r.patient_key));q=np.stack([s>=th,o[3]>=t0]);tp=(q&y).sum((2,3,4));f=(q&~y).sum((2,3,4));dd.append(2*tp/np.maximum(1,y.sum()+tp+f));fp.append(f)
  assert oldhash.hexdigest()==orig['prediction_sha256'] and newhash.hexdigest()==hh.hexdigest();d=np.array(dd);rr=np.random.default_rng(6607).integers(16,size=(10000,16));dlt=d[:,1]-d[:,0];contr={};gates={}
  for name,v,m in [('stress',dlt[:,1:].mean(1),.01),('motion',dlt[:,2],.03),('clean',dlt[:,0],-.02)]:
   c=np.percentile(v[rr].mean(1),[2.5,97.5]);contr[name]={'delta':float(v.mean()),'ci':c.tolist()};gates[name]=bool(c[0]>m if name=='clean' else v.mean()>=m and c[0]>0)
  f=np.array(fp);write('ranking_results.json',{'scope':'POST_HOC_CLOSE_CONTROL_VIEWED_VAL','status':'PASS_SCREEN_ONLY' if all(gates.values()) else 'FAIL_UNIQUE_TERM','results':{n:{'clean':float(d[:,j,0].mean()),'stress':float(d[:,j,1:].mean()),'motion':float(d[:,j,2].mean()),'mean_fp':float(f[:,j].mean())} for j,n in enumerate(['mean_rank','worst_rank'])},'contrasts':contr,'gates':gates});print((R/'ranking_results.json').read_text())
if __name__=='__main__':main()
