"""Evaluate the four measured/predicted state combinations under identical inputs."""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1137"))
import worlds

ROOT = worlds.ROOT
OUT = Path(os.environ.get("E1171_OUT",ROOT/"e1171"))
TABLES = Path(os.environ.get("E1171_TABLES",HERE))
FITS = range(113101,113109)


def run(fit):
    _,_,env,_ = worlds.REF.T.base.world("raw")
    if fit==0:
        dyn,digest = worlds.REF.load_dynamics(env,fit)
    else:
        dyn,digest = worlds.replay.dynamics(env,fit)
    for period in ("train","held","dev_raw"):
        with np.load(ROOT/f"e1122/{period}_0.npz") as saved:
            days,truth,commands = saved["day"],saved["state"],saved["zone"]
            short = saved["recorded"][:,list(saved["start"]).index(48)]
        exo = np.stack([env.day_data[d]["exo"] for d in days])
        for field,data in (("zone",commands),("state",truth)):
            np.testing.assert_array_equal(data,np.stack([env.day_data[d][field] for d in days]))
        expand = lambda a: np.repeat(a,5,axis=0)
        members = np.tile(np.arange(5),len(days))
        z = expand(truth[:,48])
        trajectory,series = [],[]
        for t in range(48,95):
            x = expand(truth[:,t])
            nh_only = x.copy()
            nh_only[:,0] = z[:,0]
            rest_only = z.copy()
            rest_only[:,0] = x[:,0]
            inputs = np.concatenate([x,nh_only,rest_only,z])
            def broadcast(a):
                return np.tile(expand(a),(4,1))
            nxt = dyn.step(inputs,broadcast(exo[:,t]),broadcast(commands[:,t]),
                           broadcast(commands[:,t-1]),np.tile(members,4))
            increments = (nxt[:,0]-inputs[:,0]).reshape(4,-1).T
            z = np.split(nxt,4)[-1]
            observed_next = expand(truth[:,t+1,0])
            series.append(np.column_stack([increments,observed_next-x[:,0],z[:,0]-observed_next]))
            trajectory.append(z.copy())
        steps = np.stack(series,axis=1).reshape(len(days),5,47,6)
        path = np.stack(trajectory,axis=1).reshape(len(days),5,47,5)
        np.testing.assert_allclose(np.cumsum(steps[...,3]-steps[...,4],axis=2),steps[...,5],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(steps[:,:,0,:4],np.repeat(steps[:,:,0,:1],4,axis=2))
        assert np.isfinite(steps).all()
        if fit==0:
            np.testing.assert_array_equal(short,path[:,:,:24,0])
            print("reference",period,"24 afternoon transitions exact",flush=True)
            continue
        if period!="train":
            with np.load(ROOT/f"e1170/{period}_{fit}.npz") as old:
                np.testing.assert_array_equal(old["full"],path)
                np.testing.assert_array_equal(old["day"],days)
                assert old["digest"]==digest
        OUT.mkdir(exist_ok=True,parents=True)
        tmp=OUT/f"{period}_{fit}.part.npz"
        np.savez_compressed(tmp,day=days,fit=fit,digest=digest,step=steps,
                            columns=["measured","nh_only","others_only","predicted","observed_change","error"])
        tmp.replace(OUT/f"{period}_{fit}.npz")
        print(fit,period,len(days),"verified",flush=True)


if __name__=="__main__":
    run(int(sys.argv[1]))
