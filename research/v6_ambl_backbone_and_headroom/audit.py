"""Restricted AMBL NIfTI mask reader, kept out of inference."""
import gzip, struct, io, hashlib
import numpy as np
def sha(b): return hashlib.sha256(b).hexdigest()
def mask_coords(raw):
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
        h=f.read(352); assert struct.unpack_from('<i',h)[0]==348 and h[344:348]==b'n+1\x00'
        dim=struct.unpack_from('<8h',h,40); assert dim[0]==3; x,y,z=dim[1:4]
        dt,bit=struct.unpack_from('<hh',h,70); typ={2:'u1',4:'<i2',8:'<i4',16:'<f4',64:'<f8',256:'i1',512:'<u2',768:'<u4'}[dt]; assert np.dtype(typ).itemsize*8==bit
        off,slope,inter=struct.unpack_from('<3f',h,108); assert int(off)>=352 and slope in (0.,1.) and inter==0.
        if off>352: f.read(int(off)-352)
        zz=[]; yy=[]; xx=[]; size=x*y*np.dtype(typ).itemsize
        for k in range(z):
            b=f.read(size); assert len(b)==size
            a=np.frombuffer(b,dtype=typ).reshape(y,x); yi,xi=np.nonzero(a>0.5)
            if len(yi): zz.append(np.full(len(yi),k,dtype=np.int32)); yy.append(yi); xx.append(xi)
        assert not f.read(1)
        assert struct.unpack_from('<h',h,254)[0]>0
        aff=np.eye(4); aff[:3]=np.array(struct.unpack_from('<12f',h,280)).reshape(3,4)
        pix=struct.unpack_from('<8f',h,76)[1:4]
        return (x,y,z), tuple(np.concatenate(c) if c else np.array([],int) for c in (xx,yy,zz)), aff,pix
