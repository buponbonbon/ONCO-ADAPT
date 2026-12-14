"""Test whether moving identical input to another MC minibatch slot changes predictions."""
from pathlib import Path
import json
import numpy as np
import torch
from contextlib import nullcontext
from shared_dropout import shared_dropout
from scripts.run_v5_dev_correction_benchmark import V5CandidatePipeline
from onco_adapt.imaging.phase_correction_v5 import (
    build_digital_breast_phantom,predict_batched_frozen_ensemble)
from onco_adapt.models.invariant_representation_v4 import build_gain_invariant_early_channels
torch.set_num_threads(3)
dv=torch.device('cpu')
pipe=V5CandidatePipeline(Path.cwd(),dv)
ph=build_digital_breast_phantom((24,64,64),(5,3,3))
sp=ph['spacing_dhw_mm']
a=build_gain_invariant_early_channels(ph['pre'],ph['early'],eta=.05)[0]
b=build_gain_invariant_early_channels(ph['pre'],np.roll(ph['early'],3,axis=2),eta=.05)[0]
ret={}
for label,draws,mode in (('one_deterministic',1,nullcontext()),
                         ('original_mc',3,nullcontext()),
                         ('shared_mc_control',3,shared_dropout(pipe.s4_models))):
    with mode:
        u=predict_batched_frozen_ensemble(pipe.s4_models,[a,b],sp,dv,mc_per_model=draws,threshold=pipe.th_s4)
        v=predict_batched_frozen_ensemble(pipe.s4_models,[b,a],sp,dv,mc_per_model=draws,threshold=pipe.th_s4)
    ret[label]={}
    for j in range(2):
        z=u[j]['mean_prob'].astype(float)-v[1-j]['mean_prob'].astype(float)
        ret[label][str(j)]={'max_abs_prob_diff':float(np.max(np.abs(z))),
                            'mean_abs_prob_diff':float(np.mean(np.abs(z))),
                            'mask_voxel_xor':int(np.count_nonzero(u[j]['consensus_mask']!=v[1-j]['consensus_mask']))}
print(json.dumps(ret,indent=2))
