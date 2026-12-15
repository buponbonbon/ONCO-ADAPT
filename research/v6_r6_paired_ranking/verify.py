"""Independent count-based audit. No model import; no refit; private data never exported."""
from pathlib import Path
import csv,hashlib,io,json,zipfile
import numpy as np
from scipy.stats import beta
R=Path(__file__).resolve().parent; O=Path('/tmp/onco_r6_private'); A=R.parent/'onco_v6_ispy2_pilot.zip'
sha=lambda b:hashlib.sha256(b).hexdigest()
f=json.loads((R/'freeze.json').read_text());c=json.loads((R/'calibration_freeze.json').read_text());n=list(c['thresholds']);t=np.array(list(c['thresholds'].values()));assert f['code_sha256']==sha((R/'run.py').read_bytes()) and f['protocol_sha256']==sha((R/'protocol.md').read_bytes());assert c['code_sha256']==sha((R/'calibrate.py').read_bytes()) and c['protocol_sha256']==sha((R/'calibration_protocol.md').read_bytes()) and c['original_prediction_sha256']==f['prediction_sha256']
h=hashlib.sha256(); D=[]; FP=[]
with zipfile.ZipFile(A) as z:
 rows=list(csv.DictReader(io.StringIO(z.read('splits/pilot_train_val.csv').decode())))
 for i,r in enumerate(rows):
  if r['split']!='val':continue
  s=np.load(O/f'pred{i}.npy',allow_pickle=False);h.update(s.tobytes())
  with np.load(io.BytesIO(z.read('data/v4_references/ispy2/'+r['patient_key']+'.npz')),allow_pickle=False) as a:y=a['mask_ref'].astype(bool)
  dd=np.empty((2,4,4));ff=np.empty_like(dd)
  for k,th in enumerate([np.zeros(4),t]):
   for j in range(4):
    for v in range(4):
     p=s[j,v]>=th[j];tp=np.count_nonzero(p[y]);fp=np.count_nonzero(p[~y]);dd[k,j,v]=2*tp/max(1,np.count_nonzero(y)+tp+fp);ff[k,j,v]=fp
  D.append(dd);FP.append(ff)
assert h.hexdigest()==f['prediction_sha256'];d=np.array(D);fp=np.array(FP);assert d.shape==(16,2,4,4)
err=[]
for k,name in enumerate(['results.json','calibration_results.json']):
 res=json.loads((R/name).read_text())['results']
 for j,method in enumerate(n):
  x=d[:,k,j];a={'clean':x[:,0].mean(),'stress':x[:,1:].mean(),'motion':x[:,2].mean(),'mean_fp':fp[:,k,j].mean()};err.extend(abs(float(v)-res[method][m]) for m,v in a.items())
assert max(err)<1e-12
# fixed original baseline is the strongest frozen threshold for stress in this diagnostic
base=d[:,0,0];cand=d[:,1,3];df=cand-base;hcount=int((df<-.02).any(1).sum());sev=(base<.5).sum();sev_new=(cand<.5).sum();idx=np.random.default_rng(6607).integers(16,size=(10000,16));ci=lambda v:np.percentile(v[idx].mean(1),[2.5,97.5]).tolist();out={'n':16,'metrics_checked':len(err),'max_abs_error':max(err),'hashes':'PASS','calibrated_candidate_vs_original_frozen':{'stress_delta':float(df[:,1:].mean()),'stress_ci':ci(df[:,1:].mean(1)),'clean_delta':float(df[:,0].mean()),'clean_ci':ci(df[:,0]),'motion_delta':float(df[:,2].mean()),'motion_ci':ci(df[:,2]),'harm':hcount,'harm_upper95':float(beta.ppf(.95,hcount+1,16-hcount)) if hcount<16 else 1.,'severe_base':int(sev),'severe_candidate':int(sev_new),'severe_relative_reduction':float((sev-sev_new)/max(1,sev)),'mean_fp_delta':float((fp[:,1,3]-fp[:,0,0]).mean())},'zero_harm_upper95_n16':1-.05**(1/16),'minimum_n_zero_harm':29,'minimum_n_one_harm':46,'minimum_n_two_harm':61,'scope':'same viewed development patients; not independent confirmation'}
(R/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
