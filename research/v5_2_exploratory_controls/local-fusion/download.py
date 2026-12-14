from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import urllib.request, time, shutil
root=Path('/tmp/onco-replay')
base='https://zenodo-rdm.web.cern.ch/api/records/17253223/files/'
root.mkdir(parents=True,exist_ok=True)
for n in ('BreastDCEDL_AMBL_paitents.csv','sus_tum.tar.gz'):
 f=root/n
 if not f.exists():
  tmp=f.with_name(f.name+'.part')
  with urllib.request.urlopen(base+n+'/content',timeout=60) as r, tmp.open('wb') as w:
   shutil.copyfileobj(r,w)
  tmp.rename(f)
D=32*2**20
N=36
def block(i):
 f=root/f'chunk{i:03d}'; temp=f.with_suffix('.part')
 if f.is_file() and f.stat().st_size==D: return
 a=i*D; b=a+D-1
 for j in range(4):
  try:
   req=urllib.request.Request(base+f'BreastDCEDL_AMBL_dce.tar.gz/content?rangepart={2*i+72}&attempt={j}',headers={'Range':f'bytes={a}-{b}'})
   with urllib.request.urlopen(req,timeout=35) as r:
    assert r.status==206 and r.headers.get('Content-Range','').startswith(f'bytes {a}-{b}/')
    with temp.open('wb') as w: shutil.copyfileobj(r,w)
   assert temp.stat().st_size==D
   temp.rename(f)
   print('verified_range',i,flush=True)
   return
  except Exception as e:
   if j==3: raise e
   time.sleep(1)
with ThreadPoolExecutor(max_workers=12) as t: list(t.map(block,range(N)))
tmp=root/'prefix.part'
with tmp.open('wb') as w:
 for i in range(N):
  f=root/f'chunk{i:03d}'
  with f.open('rb') as r: shutil.copyfileobj(r,w)
  f.unlink()
tmp.rename(root/'prefix.tgz')
