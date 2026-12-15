import io,zipfile,hashlib,json
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from run import R,A,O,N,H,rows,mask,backbone,coarse,views,sha,write
T=np.arange(-4,8.001,.25,dtype='f')
# exact Dice curve from cumulative counts rather than each mask threshold
@torch.inference_mode()
def main():
 m=backbone();heads=[nn.Linear(8,1) for _ in N]
 for h,s in zip(heads,torch.load(O/'heads.pt',weights_only=True)):h.load_state_dict(s);h.eval()
 frozen=json.loads((R/'freeze.json').read_text());assert sha((O/'heads.pt').read_bytes())==frozen['weights_sha256'];d=[]
 with zipfile.ZipFile(A) as z:
  for i,r in enumerate(rows(z)):
   if r.split!='train':continue
   pid=str(r.patient_key)
   with np.load(io.BytesIO(z.read(f'data/v4_early_only/ispy2/{pid}.npz')),allow_pickle=False) as a:p,e=map(coarse,[a['pre'],a['early']])
   v=torch.from_numpy(views(p,e,[(1.,0),(.7,-1) if i%2==0 else (1.3,1)],m)).permute(0,2,3,4,1);y=mask(z,pid);res=[]
   for h in heads:
    ss=F.interpolate(h(v).permute(0,4,1,2,3),size=H,mode='trilinear',align_corners=False)[:,0].numpy();curve=[]
    for a in ss:
     p=np.sort(a[y]);n=np.sort(a[~y]);tp=len(p)-np.searchsorted(p,T);fp=len(n)-np.searchsorted(n,T);curve.append(2*tp/np.maximum(1,len(p)+tp+fp))
    res.append(np.mean(curve,0))
   d.append(res);print('cal',len(d),flush=True)
  avg=np.mean(d,0);idx=[len(T)-1-np.argmax(a[::-1]) for a in avg];th=T[idx];write('calibration_freeze.json',{'thresholds':dict(zip(N,map(float,th))),'train_mean_dice':dict(zip(N,[float(a[i]) for a,i in zip(avg,idx)])),'protocol_sha256':sha((R/'calibration_protocol.md').read_bytes()),'code_sha256':sha((R/'calibrate.py').read_bytes()),'original_prediction_sha256':frozen['prediction_sha256'],'n_train':32})
  ds=[];fps=[];hh=hashlib.sha256()
  for i,r in enumerate(rows(z)):
   if r.split!='val':continue
   s=np.load(O/f'pred{i}.npy',allow_pickle=False);hh.update(s.tobytes());y=mask(z,str(r.patient_key));q=s>=th[:,None,None,None,None];tp=(q&y).sum((2,3,4));fp=(q&~y).sum((2,3,4));ds.append(2*tp/np.maximum(1,y.sum()+tp+fp));fps.append(fp)
  assert hh.hexdigest()==frozen['prediction_sha256'];d=np.array(ds);fp=np.array(fps);rr=np.random.default_rng(6607).integers(16,size=(10000,16));res={n:{'clean':float(d[:,i,0].mean()),'stress':float(d[:,i,1:].mean()),'motion':float(d[:,i,2].mean()),'mean_fp':float(fp[:,i].mean())} for i,n in enumerate(N)};cs={};gates={}
  for i,n in enumerate(N[:-1]):
   for k,v,t in [('stress',(d[:,3,1:]-d[:,i,1:]).mean(1),.02),('motion',d[:,3,2]-d[:,i,2],.03),('clean',d[:,3,0]-d[:,i,0],-.02)]:
    c=np.percentile(v[rr].mean(1),[2.5,97.5]);cs[n+'_'+k]={'delta':float(v.mean()),'ci':c.tolist()};gates[n+'_'+k]=bool(c[0]>t if k=='clean' else v.mean()>=t and c[0]>0)
  write('calibration_results.json',{'scope':'POST_HOC_TRAIN_ONLY_CALIBRATION_VIEWED_VAL','status':'PASS_DIAGNOSTIC' if all(gates.values()) else 'FAIL_DIAGNOSTIC','results':res,'contrasts':cs,'gates':gates});print((R/'calibration_results.json').read_text())
if __name__=='__main__':main()
