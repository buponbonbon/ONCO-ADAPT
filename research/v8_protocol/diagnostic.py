"""V8 D0: train-only synthetic correction headroom; aggregate outputs only."""
import argparse, hashlib, io, json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from scipy.ndimage import shift
from scipy.stats import beta
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v6_r6_paired_ranking"))
from backbone_snapshot import Net, ch

PILOT = "425dcb43b04f8c138519846cb4b58900f7db9c0719de12bec51200aebf938b84"
WEIGHT = "6a44952371462359abe5e9263c3d7316974c4fed87641a25f6f825c3650061f4"
NAMES = ["clean","stress","gain_known","shift_known","joint_known","blind","blind_clean","oracle"]
def sha(b): return hashlib.sha256(b).hexdigest()
def coarse(a): return a.astype(np.float32).reshape(24,2,64,2,64,2).mean((1,3,5))
def move(a,d): return shift(a,(0,d,0),order=1,mode="constant",prefilter=False) if d else a
def blind(p,e):
    cutoff = np.median(p[p>0])
    best = None
    for d in (0,-1,1):
        a = move(e,d)
        m = (p>=cutoff)&(p>0)&(a>0)
        if m.sum()<100: continue
        v = np.log(a[m]/p[m]); q = float(np.median(v))
        score = float(np.median(abs(v-q)))
        if best is None or score<best[0]: best=(score,a/np.clip(np.exp(q),.7,1.3))
    return e if best is None else best[1]
@torch.inference_mode()
def dice(m,p,e,y):
    a=float(np.percentile(p[p>0],75))
    s=m(torch.from_numpy(ch(p,e,a)[None]))
    q=F.interpolate(s,size=y.shape,mode="trilinear",align_corners=False)[0,0].numpy()>=0
    return float(2*np.count_nonzero(q&y)/max(1,q.sum()+y.sum()))
def run(pilot,weights,out):
    torch.set_num_threads(3)
    assert sha(pilot.read_bytes())==PILOT
    with zipfile.ZipFile(weights) as z:
        raw=z.read("S3_3d_gaininv_seed17.pt")
    assert sha(raw)==WEIGHT
    ck=torch.load(io.BytesIO(raw),weights_only=True,map_location="cpu")
    m=Net(ck["in_channels"],ck["base_ch"]); m.load_state_dict(ck["state_dict"],strict=True); m.eval()
    rows=[]
    with zipfile.ZipFile(pilot) as z:
        df=pd.read_csv(io.BytesIO(z.read("splits/pilot_train_val.csv")))
        assert df.patient_key.nunique()==48 and df.split.value_counts().to_dict()=={"train":32,"val":16}
        for i,r in enumerate(df[df.split=="train"].itertuples(index=False)):
            pid=str(r.patient_key); assert "/" not in pid and chr(92) not in pid and ".." not in pid
            with np.load(io.BytesIO(z.read(f"data/v4_early_only/ispy2/{pid}.npz")),allow_pickle=False) as d:
                p,e=coarse(d["pre"]),coarse(d["early"])
            with np.load(io.BytesIO(z.read(f"data/v4_references/ispy2/{pid}.npz")),allow_pickle=False) as d:
                y=d["mask_ref"]; assert y.shape==(48,128,128) and np.isin(y,[0,1]).all(); y=y.astype(bool)
            g,d=(.7,-1) if i%2==0 else (1.3,1)
            s=g*move(e,d)
            v=[dice(m,p,a,y) for a in (e,s,s/g,move(s,-d),move(s/g,-d),blind(p,s),blind(p,e))]
            rows.append(v+[max(v[1:5])])
            print(f"completed {i+1}/32",flush=True)
    a=np.array(rows); assert a.shape==(32,8) and np.isfinite(a).all()
    ix=np.random.default_rng(8001).integers(32,size=(10000,32))
    def contrast(v):
        return {"mean":float(v.mean()),"ci95":np.percentile(v[ix].mean(1),[2.5,97.5]).tolist(),"n_gain_ge_002":int((v>=.02).sum())}
    contrasts={n:contrast(a[:,j]-a[:,1]) for j,n in enumerate(NAMES) if n not in ("clean","stress","blind_clean")}
    contrasts["blind_clean_vs_clean"]=contrast(a[:,6]-a[:,0])
    h=int(((a[:,5]-a[:,1])<-.02).sum()); o=contrasts["oracle"]
    result={"status":"DEVELOPMENT_DIAGNOSTIC","n_train":32,"n_val_image_mask_reads":0,"pilot_sha256":PILOT,"weight_sha256":WEIGHT,"script_sha256":sha(Path(__file__).read_bytes()),"torch_version":torch.__version__,"numpy_version":np.__version__,"means":dict(zip(NAMES,a.mean(0).tolist())),"contrasts_vs_stress_except_named":contrasts,"blind_stress_harm_n":h,"blind_stress_harm_upper95":float(beta.ppf(.95,h+1,32-h)) if h<32 else 1.0,"D0_screen":bool(o["mean"]>=.05 and o["ci95"][0]>0 and o["n_gain_ge_002"]>=16)}
    out.write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("pilot","weights","out"): p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args(); run(a.pilot,a.weights,a.out)
