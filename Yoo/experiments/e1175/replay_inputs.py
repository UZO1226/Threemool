"""Hold post-noon zone flows and exogenous measurements in a factorial replay."""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1170"))
import midday

ROOT = midday.ROOT
OUT = Path(os.environ.get("E1175_OUT",ROOT/"e1175"))
NAMES = ("RR","RF","FR","FF")


def run(fit):
    _,_,env,_ = midday.worlds.REF.T.base.world("raw")
    dyn,digest = midday.worlds.replay.dynamics(env,fit)
    with np.load(ROOT/f"e1170/dev_raw_{fit}.npz") as z:
        days,truth,original = z["day"],z["truth"],z["full"]
        assert z["digest"].item()==digest
    with np.load(ROOT/"e1122/dev_raw_0.npz") as z:
        np.testing.assert_array_equal(z["day"],days)
        zones=z["zone"]
    np.testing.assert_array_equal(truth,np.stack([env.day_data[d]["state"] for d in days]))
    np.testing.assert_array_equal(zones,np.stack([env.day_data[d]["zone"] for d in days]))
    exogenous = np.stack([env.day_data[d]["exo"] for d in days])
    assert exogenous.shape==(27,96,9)
    clock = [2,3]
    # Each condition uses its own previous command after the first transition.
    members = np.tile(np.arange(5),len(days))
    actual = np.repeat(truth[:,48],5,axis=0)
    flows = np.repeat(zones,5,axis=0)
    inputs = np.repeat(exogenous,5,axis=0)
    paths=[]
    for condition in NAMES:
        state = actual.copy()
        previous = flows[:,47]
        trace = []
        for t in range(48,95):
            current = flows[:,t if condition[0]=="R" else 48]
            forcing = inputs[:,t if condition[1]=="R" else 48].copy()
            forcing[:,clock] = inputs[:,t,clock]
            state = dyn.step(state,forcing,current,previous,members)
            trace.append(state)
            previous = current
        path = np.stack(trace,axis=1).reshape(27,5,47,5)
        assert np.isfinite(path).all()
        np.testing.assert_array_equal(path[:,:,0],original[:,:,0])
        if condition=="RR":
            np.testing.assert_array_equal(path,original)
        paths.append(path[:,:,:,2:].max(-1))
    OUT.mkdir(parents=True,exist_ok=True)
    file=OUT/f"fit_{fit}.part.npz"
    np.savez_compressed(file,day=days,fit=fit,digest=digest,names=NAMES,do_max=paths)
    file.replace(OUT/f"fit_{fit}.npz")
    print(fit,"RR and four first steps match original",flush=True)


if __name__=="__main__":
    run(int(sys.argv[1]))
