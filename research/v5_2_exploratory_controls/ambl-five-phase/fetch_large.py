import urllib.request as u,concurrent.futures as c,pathlib,os
URL='https://zenodo.org/api/records/17253223/files/BreastDCEDL_AMBL_dce.tar.gz/content'
SZ=32<<20
def part(i):
    a=i*SZ;b=a+SZ-1
    with u.urlopen(u.Request(URL+'?block32='+str(i),headers={'Range':f'bytes={a}-{b}'}),timeout=75) as r:
        assert r.status==206 and r.headers['Content-Range'].startswith(f'bytes {a}-{b}/')
        v=r.read(SZ+1)
    assert len(v)==SZ
    p=pathlib.Path(f'large.{i:02}');p.write_bytes(v);return i
with c.ThreadPoolExecutor(max_workers=20) as e:
    for f in c.as_completed([e.submit(part,i) for i in range(36)]):
        try: print('part',f.result(),flush=True)
        except Exception as ex: print(type(ex).__name__,str(ex)[:130],flush=True)
with open('prefix_large.gz','wb') as f:
    for i in range(36):
        p=pathlib.Path(f'large.{i:02}')
        if not p.is_file():break
        f.write(p.read_bytes())
