import concurrent.futures, requests, os
from pathlib import Path
p=Path('/tmp/onco-replay')
base='https://zenodo.org/api/records/17253223/files/'
for n in ['BreastDCEDL_AMBL_paitents.csv','sus_tum.tar.gz']:
 r=requests.get(base+n+'/content',timeout=30);r.raise_for_status();(p/n).write_bytes(r.content)
n='BreastDCEDL_AMBL_dce.tar.gz'
d=16*2**20
def dl(i):
 start=i*d; end=start+d-1
 for j in range(3):
  try:
   with requests.get(base+n+f'/content?rangepart={i}&attempt={j}',headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=35) as r:
    assert r.status_code==206 and r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'),(r.status_code,r.headers.get('Content-Range'))
    f=p/f'part{i:03d}'
    with f.open('wb') as w:
     for b in r.iter_content(2**20): w.write(b)
    assert f.stat().st_size==d
    return i
  except Exception as e:
   if j==2: raise e
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
 for i in ex.map(dl,range(20)): print(i,flush=True)
with (p/'prefix.tgz').open('wb') as w:
 for f in sorted(p.glob('part*')):
  import shutil
  with f.open('rb') as rd: shutil.copyfileobj(rd,w)
  f.unlink()
