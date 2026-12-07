"""Export only the frozen development episodes for the native e35 environment."""
from pathlib import Path
import os
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'e1285'))
from branch_length import base,root

out=Path(os.getenv('E1287_OUT',root/'e1287'))
with np.load(root/'e1285/v11.npz') as src:
    days,blocks,ratio,observed=[src[k] for k in ('days','blocks','ratio','observed')]
with np.load(root/'e1260/locked.npz') as lock:
    np.testing.assert_array_equal(days,lock['days'][68:])
_,records=base.experiment.load_development(None)
state,exo,zone=[np.stack([records[d][key] for d in days]) for key in ('state','exo','zone')]
np.testing.assert_array_equal(state[:,1:96],observed)
with (out/'inputs.npz').open('xb') as f:
    np.savez_compressed(f,days=days,blocks=blocks,ratio=ratio,state=state,exo=exo,zone=zone)
