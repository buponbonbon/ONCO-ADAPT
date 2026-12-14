"""Validate the six published-manifest checkpoint digests before installing model bytes."""
from pathlib import Path
import argparse, hashlib, json, zipfile
ap=argparse.ArgumentParser()
ap.add_argument('attachment_zip',type=Path)
ap.add_argument('--repo',type=Path,default=Path.cwd())
ap.add_argument('--install',action='store_true')
args=ap.parse_args()
manifest=json.loads((args.repo/'reports/scientific_audit_v5/dependency_reuse_manifest.json').read_text())
keep={f'artifacts/v4_seg_early_only/S{group}_3d_{prep}_seed{seed}.pt' for group,prep in ((2,'zscore'),(3,'gaininv')) for seed in (17,29,43)}
found={}
with zipfile.ZipFile(args.attachment_zip) as z:
 for rel in sorted(keep):
  expected=manifest['reused_frozen_segmenters'][rel]
  name=Path(rel).name
  info=z.getinfo(name)
  if info.file_size!=expected['size_bytes']: raise ValueError(f'Size mismatch: {name}')
  blob=z.read(info)
  h=hashlib.sha256(blob).hexdigest()
  if h!=expected['sha256']: raise ValueError(f'SHA-256 mismatch: {name}')
  found[rel]=blob
  print(name,h,len(blob))
if args.install:
 for rel,blob in found.items():
  dst=args.repo/rel
  dst.parent.mkdir(parents=True,exist_ok=True)
  if dst.exists():
   if dst.read_bytes()!=blob: raise FileExistsError(dst)
  else: dst.write_bytes(blob)
