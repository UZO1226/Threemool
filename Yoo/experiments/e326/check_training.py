"""Verify independently replayed late actions at both horizons before collecting every candidate."""
from pathlib import Path
import sys
import numpy as np
from training import PROJECT, HistoricalStudy, counterfactuals, scaled_delta, successor
from day_costs import costs


def verify(root):
    study=HistoricalStudy(10,root/PROJECT)
    days=study.dates["fit"]
    base,effects,volume=counterfactuals(study,"raw",days,{d:successor(d) for d in days},starts=(72,78))
    cell=root/"e325_overnight"/"s10"/"fit"/"raw"
    def as_trace(f):
        return np.stack([f[k] for k in ("air","nh4","max_do")],axis=2)
    with np.load(cell/"neutral.npz") as f:
        target=as_trace(f)
    np.testing.assert_array_equal(target,as_trace(base))
    for step in (72,78):
        for j,name in enumerate(("flat","front","back"),1):
            with np.load(cell/f"t{step}_{name}.npz") as f:
                changed=as_trace(f)
            for i,h in enumerate((95,120)):
                neutral=costs(target[:,:h])
                expected=scaled_delta(costs(changed[:,:h])-neutral,h)
                np.testing.assert_allclose(effects[i,:,3*(step//6)+j],expected,rtol=0,atol=1e-9)
                np.testing.assert_allclose(volume[i],neutral[:,0],rtol=0,atol=1e-9)
    print("six actions, 60 paired trajectories, two physical horizons verified")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
