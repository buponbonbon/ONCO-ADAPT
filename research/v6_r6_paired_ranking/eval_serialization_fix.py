"""R6 reporting-only fix; preserve original source and locked predictions."""
import json
import numpy as np
import run
run.write=lambda n,x:(run.R/n).write_text(json.dumps(x,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v))+'\n')
run.evaluate()
