"""Batch QC of displayed B1 percent export, aggregate fields only."""
import argparse, collections, io, json, zipfile
from pathlib import Path
import numpy as np
import pydicom

def run(path):
    r=[]
    for f in sorted(Path(path).glob("b1*.zip")):
        codes=set(); n=0; valid=0; units=set(); bm=ph=0
        with zipfile.ZipFile(f) as z:
            for m in z.namelist():
                if not m.endswith(".dcm"):continue
                content=z.read(m)
                d=pydicom.dcmread(io.BytesIO(content),stop_before_pixels=True)
                k=str(d.ImageType[2])
                if k=="PHASE MAP":ph+=1
                if k!="M_B1":continue
                bm+=1;units.add(str(d.RescaleType))
                if str(d.RescaleType)!="%":raise ValueError("B1 units are not %")
                a=pydicom.dcmread(io.BytesIO(content)).pixel_array
                codes.update(np.unique(a).tolist());n+=a.size
                x=a*float(d.RescaleSlope)+float(d.RescaleIntercept)
                valid+=int(np.count_nonzero((x>0)&(x<199.9)))
        if not bm:raise ValueError("series has no B1 map")
        r.append((len(codes),bm,ph,units,n,valid))
    if not r:raise ValueError("no series")
    return dict(series=len(r),raw_codes_per_series=dict(collections.Counter(j[0] for j in r)),
                slices_every_series=sorted(set(j[1] for j in r)),phase_slices_every_series=sorted(set(j[2] for j in r)),
                rescale_units=sorted({u for j in r for u in j[3]}),
                n_voxels_in_exported_map_geometry=sum(j[4] for j in r),n_B1_percent_gt0_lt199_9=sum(j[5] for j in r))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("local_directory"); a=p.parse_args();print(json.dumps(run(a.local_directory),indent=2))
