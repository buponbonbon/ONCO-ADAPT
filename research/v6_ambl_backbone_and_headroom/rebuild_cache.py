"""Rebuild the private deterministic K=3 mask cache; never accesses reference masks."""
import argparse, hashlib, io, zipfile, time
from pathlib import Path
import numpy as np, torch, pandas as pd
from scipy.ndimage import label
from backbone_snapshot import Net,ch,resize
L=(32,96,96); H=(48,128,128)
EXPECTED={'S3_3d_gaininv_seed17.pt':'6a44952371462359abe5e9263c3d7316974c4fed87641a25f6f825c3650061f4','S3_3d_gaininv_seed29.pt':'7631d17d2115e596cee83c6f3a69f8dc0da335f49f300385759c6f5dea06729e','S3_3d_gaininv_seed43.pt':'8f0e2afdbadb21e4a49091ae8d4a2733c9f57f1c3ae744b50a40b24cd882706d'}
torch.set_num_threads(4)
@torch.inference_mode()
def pred(models,x,grid):
    xt=torch.from_numpy(resize(x,grid)[None]);return resize(torch.stack([torch.sigmoid(m(xt))[0,0] for m in models]).mean(0).numpy(),H)
def post(p,sp):
    lab,n=label(p>=.5)
    if n==0:return np.zeros(H,bool)
    sizes=np.bincount(lab.ravel());sizes[0]=0;keep=np.where(sizes*np.prod(sp)/1000>=.08)[0]
    if len(keep)==0:
        best=sizes.argmax();return lab==best if p[lab==best].max()>=.65 else np.zeros(H,bool)
    return np.isin(lab,keep)
def topmean(x):
    a=x.ravel(); k=max(1,int(np.ceil(.001*len(a))));return float(np.partition(a,-k)[-k:].mean())
def ranks(x,p):
    y=resize(resize(x,L),H);weight=(1-p)*(x[0]>.12); pe=np.maximum(x[3]-y[3],0)*weight
    generic=np.abs(x[0]-y[0])*weight; pp=np.clip(p,1e-6,1-1e-6);ent=-pp*np.log(pp)-(1-pp)*np.log(1-pp)
    return [topmean(pe),1-float(p.max()),float(ent[p>=.05].mean()) if (p>=.05).any() else float(ent.mean()),topmean(generic)]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,required=True); ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--start',type=int,default=0); ap.add_argument('--end',type=int,default=63)
    a=ap.parse_args(); P=a.input; CACHE=a.cache; CACHE.mkdir(parents=True,exist_ok=True)
    assert 0<=a.start<=a.end<=63
    t=time.monotonic();models=[]
    meta=pd.read_csv(P/'BreastDCEDL_AMBL_paitents.csv'); ids=sorted(meta.loc[meta.n_tum>=1,'pid']); assert len(ids)==63
    with zipfile.ZipFile(P/'onco_adapt_v5_frozen_checkpoints.zip') as w:
        for name,h in EXPECTED.items():
            raw=w.read(name);assert hashlib.sha256(raw).hexdigest()==h;ck=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu');m=Net(ck['in_channels'],ck['base_ch']);m.load_state_dict(ck['state_dict'],strict=True);m.eval();models.append(m)
    with zipfile.ZipFile(P/'v5_2_fresh_ambl_early.zip') as z:
        names={Path(n).stem:n for n in z.namelist() if n.endswith('.npz')};assert set(names)==set(ids)
        for i in range(a.start,a.end):
            with np.load(io.BytesIO(z.read(names[ids[i]])),allow_pickle=False) as d:
                pre,early,sp=d['pre'],d['early'],d['spacing_dhw_mm']; ns=tuple(map(int,d['native_shape_dhw'])); aff=d['native_affine']; x=ch(pre,early,float(np.percentile(pre[pre>0],75)))
            pl=pred(models,x,L); priority=ranks(x,pl);ph=pred(models,x,H);masks=np.stack([np.packbits(post(pl,sp)),np.packbits(post(ph,sp))]);np.savez_compressed(CACHE/f'{i:02d}.npz',ns=ns,aff=aff,priority=priority,masks=masks);print(f'predicted {i+1}/63 elapsed {time.monotonic()-t:.1f}',flush=True)
if __name__=='__main__':main()
