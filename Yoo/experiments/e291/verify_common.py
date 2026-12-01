"""Enumerate individual candidate schedules independently at each observed beginning of day."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from prescribe import CAUSAL, MODES, PROJECT, STAGES, WORLDS, by_date
from run_common import read_tables
from profile_results import report


def choose(cost,volume,indices,pooled):
    best_code,best_saving=0,0.
    selected=cost[:,indices]
    water=selected[...,1:].mean(axis=1)
    for j in range(1,cost.shape[2]):
        savings=[]
        for w in range(len(cost)):
            denominator=sum(volume[w,i] for i in indices)
            savings.append(100*sum(cost[w,i,j,0] for i in indices)/denominator if denominator>0 else 0.)
        value=float(np.mean(savings)) if pooled else min(savings)
        measures=water[:,j].mean(axis=0,keepdims=True) if pooled else water[:,j]
        if all(nh<=0 and oxygen<=0 and concentration<=.05 for nh,oxygen,concentration in measures):
            if value>best_saving:
                best_code,best_saving=j,value
    return best_code


def from_sensor(model,x,method):
    n=len(model["day"])
    if method=="uniform_common":
        ind=list(range(n))
    else:
        distance=[sum(((v-xi)/s)**2 for v,xi,s in zip(row,x,model["sd"])) for row in model["obs"]]
        ind=sorted(range(n),key=lambda i:(distance[i],model["day"][i]))[:4]
    return choose(model["cost"],model["volume"],ind,method=="neighbors_average")


def verify(root,seed,stages):
    folder=root/PROJECT/f"s{seed}"
    with np.load(folder/"model.npz") as model:
        for stage in stages:
            data=by_date(read_tables(root,seed,stage,False))
            for w,label in enumerate(WORLDS):
                for mode in MODES:
                    expected=[]
                    for i,x in enumerate(data["obs"]):
                        if mode in CAUSAL:
                            code=from_sensor(model,x,mode)
                        elif mode=="common_oracle":
                            code=choose(data["cost"],data["volume"],[i],False)
                        else:
                            code=choose(data["cost"][w:w+1],data["volume"][w:w+1],[i],False)
                        expected.append(code)
                    with np.load(folder/stage/label/f"{mode}.npz") as f:
                        inverse=np.searchsorted(data["day"],f["day"])
                        ids=f["profile"]
                        assert ((ids!=0).sum(axis=1)<=1).all()
                        code=((ids!=0)*(3*np.arange(7)+ids)).sum(axis=1)
                        np.testing.assert_array_equal(code,np.asarray(expected)[inverse])
    print(seed,"schedules verified",",".join(stages),flush=True)


def check_bounds(root,seed):
    folder=root/PROJECT/f"s{seed}"
    m=pd.read_csv(folder/"metrics.csv")
    bound=pd.read_csv(folder/"bounds.csv").set_index("stage")
    assert len(bound)==4 and bound.index.is_unique
    for (stage,method),group in m.groupby(["stage","method"]):
        if method=="world_oracle":
            continue
        assert len(group)==2
        water=(group.nh<=0)&(group["do"]<=0)&(group.mean_nh4<=.05)
        if water.all():
            assert group.saving_pct.min()<=bound.loc[stage,"upper_pct"]+1e-8


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--stages",choices=STAGES,nargs="+",default=STAGES)
    args=p.parse_args()
    seeds=[args.seed] if args.seed is not None else list(range(10,15))
    for seed in seeds:
        verify(args.root,seed,args.stages)
        if tuple(args.stages)==tuple(STAGES):
            check_bounds(args.root,seed)
    if args.seed is None and tuple(args.stages)==tuple(STAGES):
        report(args.root,seeds,STAGES,WORLDS,PROJECT,dict.fromkeys(MODES,PROJECT))
