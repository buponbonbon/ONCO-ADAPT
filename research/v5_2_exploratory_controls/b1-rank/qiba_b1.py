"""B1 v13 external digital reference: known correction factors and tissue T1."""
import argparse,hashlib,io,json,re,zipfile
import numpy as np
import pydicom
from rank_b1 import nominal_ratio,evaluate_pair

SHA='e50fdb2303bcf8dd1e8cd0e982d4f5b0e5c46c02fe460dde0b51ddd2080f6898'
def frame(z,fs,i):
    suffix=f'_{i:03d}.dcm'
    match=[m for m in fs if m.endswith(suffix)]
    assert len(match)==1,(i,len(match))
    d=pydicom.dcmread(io.BytesIO(z.read(match[0])))
    assert float(d.RepetitionTime)==5 and float(d.FlipAngle)==25
    return d.pixel_array.astype(float)
def run(archive):
    with open(archive,'rb') as fd:assert hashlib.file_digest(fd,'sha256').hexdigest()==SHA
    coords=np.array([(x,y) for y in (15,25,35,45,55,65) for x in (5,15,25,35,45)])
    xy=(coords[:,1],coords[:,0])
    zero=(np.array([2,3,4,5,6]),np.array([27,32,37,42,47]))
    c0=np.cos(np.deg2rad(25))
    E0=np.exp(-5/1000.) # documented dynamic tissue baseline T1
    stacks=[];corr=[]; cf=[]; ctrl=[]
    with zipfile.ZipFile(archive) as z:
        names=[m for m in z.namelist() if m.startswith('B1_Correction_v13/') and '/DICOM_dyn/' in m and m.endswith('.dcm')]
        for f in (.8,.9,1.1,1.2):
            pct=int(round(100*(f-1)))
            subset=[m for m in names if f'_{pct:+d}Percent_' in m]
            assert len(subset)>480
            pre=frame(z,subset,1)
            raw=[]
            for i in (120,240,480):
                post=frame(z,subset,i)
                assert np.min(pre[xy])>0 and np.min(pre[zero])>0
                raw.append(post[xy]/pre[xy]);ctrl.extend((post[zero]/pre[zero]).tolist())
            stacks.append(raw);corr.append(nominal_ratio(raw,E0,1.,np.cos(np.deg2rad(25*f)),c0));cf.append(f)
    a=np.asarray(stacks); b=np.asarray(corr)
    ii,jj=np.triu_indices(30,1)
    raw=np.stack((a[...,ii],a[...,jj]),axis=-1)
    e=np.full(raw.shape,E0)
    s,base,v=evaluate_pair(raw,e,e,(.9,1.1),(np.cos(np.deg2rad(30)),np.cos(np.deg2rad(20))),c0)
    nominal=np.stack((b[...,ii],b[...,jj]),axis=-1)
    nc=np.sign(nominal[...,0]-nominal[...,1])
    # Quantization can create ties; check disagreements only for strict pairs.
    return dict(archive_sha256=SHA,pre=1,post=[120,240,480],flip_scale=cf,
       matched_patch_times=90,conditions_independent_patients=0,
       median_raw_flip_spread=float(np.median(np.ptp(a,axis=0))),
       median_nominal_flip_spread=float(np.median(np.ptp(b,axis=0))),
       max_nominal_flip_spread=float(np.max(np.ptp(b,axis=0))),
       zero_patch_max_abs_ratio_deviation=float(np.max(np.abs(np.asarray(ctrl)-1))),
       pair_angle_time_cells=int(s.size),certified_shared=int(np.sum(s!=0)),certified_separate=int(np.sum(base!=0)),
       certified_wrong_vs_known_parameter_corrected=int(np.sum((s!=0)&(nc!=0)&(s!=nc))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');a=p.parse_args();print(json.dumps(run(a.archive),indent=2))
