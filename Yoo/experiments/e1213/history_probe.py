"""Apply full and equal-length corrections along the observed NH4 error directions."""
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / "e1212"))
from sensors import ARMS, WORLDS, allowed_days, old, proposals

SOURCE = old.root / "e1212"
OUT = Path(os.environ.get("E1213_OUT",old.root / "e1213"))
TABLES = Path(os.environ.get("E1213_TABLES",HERE))
MASKS = ("sim","level","history","both","matched_level","matched_history")


def inputs(sim,real):
    x = np.repeat(sim[None],6,axis=0)
    x[1,...,0] = real[...,0]
    x[2,...,11:] = real[...,11:]
    x[3,...,0] = real[...,0]
    x[3,...,11:] = real[...,11:]
    delta = real.astype(float)-sim
    level = delta[...,0]
    hist = delta[...,11:]
    length = np.linalg.norm(hist,axis=-1)
    common = np.minimum(abs(level),length)
    fraction = np.divide(common,length,out=np.zeros_like(length),where=length>0)
    x[4,...,0] = sim[...,0]+np.sign(level)*common
    x[5,...,11:] = sim[...,11:]+fraction[...,None]*hist
    return x


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days = allowed_days()
    validity = []
    for world in WORLDS:
        with np.load(SOURCE/f"{world}_observations.npz") as z:
            np.testing.assert_equal(z["days"],days)
            x = inputs(z["sim"],z["real"])
        for i,mask in enumerate(MASKS):
            invalid = (x[i,...,0,None]-x[i,...,11:] < -1e-5).any(-1)
            validity.append([world,mask,invalid.mean()])
        for seed in range(8):
            agents = [old.load(a,seed) for a in ARMS[:2]]
            q = np.stack([proposals(agent,x) for agent in agents]+[proposals(agents[0],x,True)])
            with np.load(SOURCE/f"{world}_{seed}.npz") as z:
                endpoints = z["commands"][:,:2]
            np.testing.assert_allclose(q[:,[0,3]],endpoints,atol=.03,rtol=0)
            np.testing.assert_allclose(q[2,[2,5]],q[2,[0,0]],atol=.03,rtol=0)
            assert np.isfinite(q).all() and q.min()>=0 and q.max()<=9000
            dest = OUT / f"{world}_{seed}.npz"
            tmp = dest.with_suffix(".partial.npz")
            np.savez_compressed(tmp,commands=q,days=days,arms=ARMS,masks=MASKS)
            tmp.replace(dest)
            print(world,seed,flush=True)
    pd.DataFrame(validity,columns="world mask negative_past_fraction".split()).to_csv(TABLES/"validity.csv",index=False)


if __name__=="__main__":
    main()
