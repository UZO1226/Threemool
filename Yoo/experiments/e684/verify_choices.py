"""Check integer witnesses against the physical traces and stored branch-specific controllers."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from continuation_limits import HERE,Controller,KEY,prior,MENUS
from all_prefixes import sources,reached,PROJECT
from check_history import physical,sensor


def verify(root):
    table = pd.read_csv(HERE/"bounds.csv")
    key = ["method","seed","stage","menu","scope"]
    expected = table.loc[table.integer,key].set_index(key).index
    proof = pd.read_csv(HERE/"witness.csv")
    assert set(proof.groupby(key).groups)==set(expected)
    decisions = pd.read_csv(HERE.parent/"e683/decisions.csv").set_index(KEY+["mode"])
    with np.load(root/"e683_retrained_controllers/controllers.npz") as archive:
        models = {k[:-7]:Controller.restore(archive,k[:-7]) for k in archive if k.endswith("_center")}
    logs = reached.logs()
    metrics = []
    for cell,group in proof.groupby(["seed","stage","world"]):
        seed,stage,world = cell
        day,member,code,_,off,release,_ = sources(root,cell,logs)
        with np.load(root/PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as archive:
            paths = np.stack((release,archive["traces"]),axis=1).reshape(12,*off.shape)
        ids = pd.MultiIndex.from_arrays([day,member],names=["day","member"])
        rr = np.arange(len(day))
        for (method,menu,scope),g in group.groupby(["method","menu","scope"]):
            chosen = g.set_index(["day","member"]).loc[ids]
            arm,pick = chosen.arm.to_numpy(),chosen.pick.to_numpy()
            free60,free75 = MENUS[menu]
            np.testing.assert_array_equal(arm//4,pick//(2**(free60+free75)))
            if free60:
                np.testing.assert_array_equal(arm//2%2,pick//(2**free75)%2)
            if free75:
                np.testing.assert_array_equal(arm%2,pick%2)
            trace = paths[arm,rr]
            policy = decisions.xs((*cell,method),level=["seed","stage","world","mode"]).loc[ids]
            for i in np.flatnonzero(code):
                p,b = arm[i]//4,arm[i]//2
                ctx = policy.training_context.iat[i]
                model = models[f"{'native' if ctx==-1 else ctx}_{policy.cutoff.iat[i]}"]
                t = 15+6*((code[i]-1)//3)
                history = np.concatenate([sensor(trace[i],t+j) for j in range(3)])
                if not free60:
                    assert model.choose(1+p,history[:10])[0]==b%2
                if not free75:
                    assert model.choose(4+b,history)[0]==arm[i]%2
            for end in prior.nearby.ENDS:
                base = physical(off,end).mean(axis=0)
                change = physical(trace,end).mean(axis=0)-base
                saved = -100*change[0]/base[0]
                assert saved>=.5-1e-8 and (change[1:]<=prior.nearby.policy.LIMIT[1:]+1e-8).all()
                metrics.append(dict(method=method,seed=seed,stage=stage,world=world,menu=menu,scope=scope,
                                    end=end,saving=saved)|dict(zip(prior.nearby.FIELDS,change)))
    paired = proof.query("scope=='paired'").pivot(index=key+["day","member"],columns="world",values="pick")
    np.testing.assert_array_equal(paired.raw,paired.refit)
    pd.DataFrame(metrics).to_csv(HERE/"verified_endpoints.csv",index=False)
    print(len(metrics),"physical endpoints and",len(proof),"witness assignments verified")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
