from pathlib import Path
import json, time
import numpy as np
import torch
from scripts.run_v5_dev_correction_benchmark import V5CandidatePipeline
from onco_adapt.imaging.phase_correction_v5 import build_digital_breast_phantom
t=time.monotonic()
torch.set_num_threads(4)
pipe=V5CandidatePipeline(Path.cwd(),torch.device('cpu'))
print('WORKING_LOAD',len(pipe.s2_models),len(pipe.s4_models),pipe.th_s2,pipe.th_s4,flush=True)
p=build_digital_breast_phantom(shape_dhw=(24,64,64),spacing_dhw_mm=(5,3,3))
r=pipe.run_single_scan_condition(p['pre'],p['early'],p['spacing_dhw_mm'],include_tta36=False)
masks=r['masks_canon']
assert {'RG_seq','B1_s2_zscore'}<=set(masks)
assert all(m.shape==p['pre'].shape for m in masks.values())
res=dict(models=len(pipe.s2_models)+len(pipe.s4_models),thresholds=[pipe.th_s2,pipe.th_s4],shape=p['pre'].shape,masks={k:int(np.count_nonzero(m)) for k,m in masks.items()},valid=r['cand_valid'],seconds=time.monotonic()-t)
Path('/tmp/onco-replay/smoke.json').write_text(json.dumps(res,indent=2))
print(json.dumps(res),flush=True)
