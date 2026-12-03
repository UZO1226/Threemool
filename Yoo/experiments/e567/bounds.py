"""Test whether four aeration budget policies span the joint period target."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e566 import budget
from e560 import components

PROJECT="e567_budget_policy_bounds"


def load(root,seed,stage,world,extra=()):
    folder=f"s{seed}"
    with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
        days,members=f["day"],f["member"]
        neutral=np.stack([f[k] for k in ("air","nh4","max_do")],axis=2)
    paths=[]
    sources=[(m,budget.dose.PROJECT if m=="full" else budget.PROJECT) for m in budget.METHODS]
    for method,project in [*sources,*extra]:
        with np.load(root/project/folder/f"{stage}_{world}_{method}.npz") as f:
            np.testing.assert_array_equal(f["day"],days)
            np.testing.assert_array_equal(f["member"],members)
            paths.append(f["trace"])
    trace=np.stack(paths)
    costs=[]
    for end in (95,120):
        zero=budget.physical(neutral[:,:end])
        change=budget.physical(trace[:,:,:end])-zero
        change[...,0]*=100/zero[:,0].mean()
        costs.append(change/len(days))
    return (days,members,None,None,np.stack(costs,axis=2).swapaxes(0,1),trace,neutral)


def run(root,seed):
    reference=pd.read_csv(root/budget.PROJECT/f"s{seed}"/"metrics.csv")
    results=[]
    for stage in ("fit","check"):
        cases=[load(root,seed,stage,w) for w in budget.pi.WORLDS]
        for i in (0,1):
            np.testing.assert_array_equal(cases[0][i],cases[1][i])
        values={}
        groups=[(k,[i]) for i,k in enumerate(budget.METHODS)]+[("endpoints",[0,1]),("four",list(range(4)))]
        for name,ids in groups:
            arms=np.broadcast_to(np.array(ids)[:,None],(len(ids),len(cases[0][0])))
            v=np.array(components.bound(cases,[arms,arms]))
            if len(ids)==1:
                fixed=reference.query("stage==@stage and method==@name")
                expected=fixed.saving.min() if fixed.water.all() else -np.inf
                np.testing.assert_allclose(v,expected,rtol=0,atol=2e-7)
            values[name]=v
            for scope,score in zip(("shared","independent"),v):
                results.append(dict(seed=seed,stage=stage,method=name,scope=scope,water=np.isfinite(score),
                                    saving=score if np.isfinite(score) else np.nan,half=score>=.5-1e-8))
        for name in budget.METHODS+("endpoints",):
            assert (values["four"]>=values[name]-2e-7).all()
        print(seed,stage,"fixed methods and optimal physical allocations verified",flush=True)
    dest=root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(results).to_csv(dest/"bounds.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed)
    else:
        pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/"bounds.csv") for s in range(10,15)]).to_csv(HERE/"bounds.csv",index=False)
