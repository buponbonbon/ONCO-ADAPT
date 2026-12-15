"""Independent aggregate audit of R4's private predictions. Never runs inference."""
from pathlib import Path
import hashlib,io,json,zipfile,csv
import numpy as np
R=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
f=json.loads((R/'freeze.json').read_text()); r=json.loads((R/'results.json').read_text()); assert sha((R/'screen.py').read_bytes())==f['code_sha256'];assert sha((R/'protocol.md').read_bytes())==f['protocol_sha256']
with zipfile.ZipFile(R.parent/'onco_v6_ispy2_pilot.zip') as z:
 rows=list(csv.DictReader(io.StringIO(z.read('splits/pilot_train_val.csv').decode()))); assert len(rows)==48
 ix=sorted([i for i,x in enumerate(rows) if x['split']=='train'],key=lambda i:sha(('R4-locked-'+rows[i]['patient_key']).encode()))[:8]
 h=hashlib.sha256(); vals={n:[] for n in r['results']}
 for j,i in enumerate(ix):
  s=np.load(R/'private'/f'{j}.npy',allow_pickle=False); h.update(s.tobytes());pid=rows[i]['patient_key'];assert rows[i]['split']=='train'
  with np.load(io.BytesIO(z.read(f'data/v4_references/ispy2/{pid}.npz')),allow_pickle=False) as a:y=a['mask_ref'].astype(bool)
  missed=y&~((s[0]>=0)|(s[1]>=0)); assert missed.any()
  for k,n in enumerate(r['results']):
   p=s[k]>=r['results'][n]['GT_only_threshold'];tp=np.count_nonzero(p&y);fp=np.count_nonzero(p&~y);den=np.count_nonzero(p)+np.count_nonzero(y);vals[n].append((2*tp/max(1,den),np.count_nonzero(p&missed)/np.count_nonzero(missed),fp))
 assert h.hexdigest()==f['prediction_sha256']
 for n,a in vals.items():
  a=np.asarray(a);v=r['results'][n]['matched'];assert abs(a[:,0].mean()-v['dice'])<1e-12 and abs(a[:,1].mean()-v['outside_recall'])<1e-12 and int(a[:,2].sum())==v['fp']
 other=[n for n in vals if n!='missed_weight']; b=max(other,key=lambda n:np.mean(np.asarray(vals[n])[:,0])); d=np.asarray(vals['missed_weight'])[:,0]-np.asarray(vals[b])[:,0]; rec=np.mean(np.asarray(vals['missed_weight'])[:,1])-max(np.mean(np.asarray(vals[n])[:,1]) for n in other);g={'recall_gain':bool(rec>=.10),'dice_NI':bool(d.mean()>=-.01),'wins_minus_losses':bool(np.count_nonzero(d>1e-9)-np.count_nonzero(d< -1e-9)>=3),'matched_fp':all(abs(np.asarray(a)[:,2].sum()-r['fp_budget'])<=max(1,.01*r['fp_budget']) for a in vals.values())};assert g==r['gates']; assert not all(g.values())
 out={'status':'NO_GO_SCIENTIFIC','matched_metric_verification':'PASS','methods':len(vals),'patients':len(ix),'gates':g,'source_and_protocol_hashes':'PASS','prediction_digest':'PASS','originality_score':None,'evidence_score':None,'independent_holdout_used':False,'F01_to_F14':'NOT_EVALUATED_ON_INDEPENDENT_COHORT','pr_url':None,'reason':'A/B/C rejected; R4 known weighted 3D head fails three effect gates; full strong comparator and prospective holdout absent'};(R/'verdict.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
