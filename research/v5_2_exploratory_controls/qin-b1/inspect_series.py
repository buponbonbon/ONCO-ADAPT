"""Metadata-only scout; emits no subject identifiers and no pixel data."""
import io,json,zipfile
from collections import Counter
from pathlib import Path
import pydicom

def fmt(v):
    if v is None:return "missing"
    try:return tuple(str(x) for x in v) if not isinstance(v,(str,bytes)) and hasattr(v,'__iter__') else str(v)
    except TypeError:return str(v)

def scan(path):
    fields=("ImageType","Rows","Columns","PixelSpacing","SliceThickness","FlipAngle","EchoTime",
            "RepetitionTime","TriggerTime","TemporalPositionIdentifier","NumberOfTemporalPositions",
            "NumberOfFrames","RescaleSlope","RescaleIntercept","RescaleType","ComplexImageComponent",
            "AcquisitionContrast","Manufacturer","ManufacturerModelName","Units")
    counters={x:Counter() for x in fields}
    geo=Counter();pix=Counter(); n=0
    with zipfile.ZipFile(path) as z:
        for m in z.namelist():
            if not m.lower().endswith('.dcm'):continue
            d=pydicom.dcmread(io.BytesIO(z.read(m)),stop_before_pixels=True)
            n+=1
            for x in fields:counters[x][str(fmt(d.get(x)))]+=1
            geo[str(fmt(d.get("ImagePositionPatient")))]+=1
            for tag in ((0x2005,0x100e),(0x2005,0x100d),(0x2001,0x1008),(0x2001,0x101b)):
                v=d.get(tag)
                if v is not None:
                    pix[f'{tag[0]:04X},{tag[1]:04X} '+str(fmt(v.value))]+=1
    return dict(instances=n, fields={k:dict(v.most_common(8)) for k,v in counters.items()},
                distinct_positions=len(geo)-('missing' in geo),position_multiplicity=dict(Counter(geo.values())),
                private_numeric_scale_tag_examples=dict(pix.most_common(12)))
if __name__=='__main__': print(json.dumps({p.stem:scan(p) for p in sorted(Path('.').glob('*.zip'))},indent=2))
