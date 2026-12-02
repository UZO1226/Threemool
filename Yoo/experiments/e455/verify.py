"""Reintegrate witness assignments and independently test one-hot feasibility."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e440"))
import stable


def feasible(cost):
    n,k=cost.shape[:2]
    if (cost.min(axis=1).sum(0)>1e-9).any():
        return False
    matrix=cost.reshape(n*k,-1).T
    one=np.repeat(np.eye(n),k,axis=1)
    solution=milp(np.zeros(n*k),integrality=np.ones(n*k),bounds=Bounds(0,1),
                  constraints=[LinearConstraint(one,1,1),LinearConstraint(matrix,-np.inf,0.)])
    assert solution.status in (0,2)
    if solution.success:
        selected=np.rint(solution.x).astype(int).reshape(n,k)
        np.testing.assert_array_equal(selected.sum(1),np.ones(n))
        assert cost[np.arange(n),selected.argmax(1)].sum(0).max()<=1e-8
    return solution.success


def run(root):
    flags=pd.read_csv(HERE/"bounds.csv").set_index(["seed","stage","boundary","mode"]).feasible
    table=pd.read_csv(HERE/"metrics.csv").set_index(["seed","stage","boundary","mode","world","endpoint"])
    choices=pd.read_csv(HERE/"choices.csv")
    for seed in range(10,15):
        for stage in stable.STAGES:
            cells=[stable.load(root,seed,stage,w) for w in stable.WORLDS]
            for boundary in ("carry","all"):
                rows=choices.query("seed==@seed and stage==@stage and boundary==@boundary")
                matrices=[]
                for w,c in zip(stable.WORLDS,cells):
                    fixed=rows.query("world==@w").set_index("mode")
                    menus=np.column_stack([np.fromstring(fixed.loc[m,"masks"],sep=",",dtype=int)
                                           for m in ("joint","raw","refit")])
                    n=len(menus)
                    costs=c.contributions[np.arange(n)[:,None],np.searchsorted(stable.MASKS,menus)]
                    matrices.append(costs if boundary=="all" else costs[:,:,:2])
                    for mode,r in fixed.iterrows():
                        select=np.fromstring(r.expert,sep=",",dtype=int)
                        mask=menus[np.arange(n),select]
                        np.testing.assert_array_equal(mask,np.fromstring(r.masks,sep=",",dtype=int))
                        value=c.delta[np.arange(n),np.searchsorted(stable.MASKS,mask)].mean(0)
                        savings=-100*value[:,0]/c.air_base
                        for j,end in enumerate(stable.CONDITIONS):
                            rec=table.loc[seed,stage,boundary,mode,w,end]
                            np.testing.assert_allclose([*value[j],savings[j]],rec[["air","nh","do","mean_nh4","saving_pct"]].to_numpy(float),atol=1e-8,rtol=0)
                for menu,ids in (("two",[1,2]),("three",[0,1,2])):
                    options=[a[:,ids] for a in matrices]
                    assert feasible(np.concatenate(options,axis=2))==flags.loc[seed,stage,boundary,menu+"_paired"]
                    assert all(feasible(a) for a in options)==flags.loc[seed,stage,boundary,menu+"_free"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
