"""Separate the learned action menus from the sensor partition that uses them."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e443"))
from pairs import assignment, stable

PROJECT = "e445_learned_menu_partition"


def partition(cell, table, method):
    left = np.zeros(len(cell.day), bool)
    menu = np.zeros((len(left),2), int)
    for day in np.unique(cell.day):
        r = table.loc[day]
        group = cell.day==day
        active = group & np.isfinite(cell.inputs[:,0])
        menu[group] = np.searchsorted(stable.MASKS,[r.left,r.right])
        if (method=="axis" and r.feature=="constant") or (method=="projection" and r["first"]=="constant"):
            left[group] = True
            continue
        f = stable.FEATURES.index(r.feature if method=="axis" else r["first"])
        x = cell.inputs[active,f]
        if method=="projection" and r["second"]:
            j = stable.FEATURES.index(r["second"])
            mean, sd = np.array(json.loads(r.center)), np.array(json.loads(r.scale))
            x = (x-mean[f])/sd[f] + r.sign*(cell.inputs[active,j]-mean[j])/sd[j]
        left[active] = x <= r.threshold
    _, dates = np.unique(cell.day,return_inverse=True)
    group = dates*2 + ~left
    actual = np.where(left,menu[:,0],menu[:,1])
    actual[~np.isfinite(cell.inputs[:,0])] = 0
    return menu,group,actual


def leaf_solution(cells, groups, robust):
    costs = []
    for c,g in zip(cells,groups):
        data = c.contributions if robust else c.contributions[:,:,:2]
        sums = np.zeros((24,*data.shape[1:]))
        np.add.at(sums,g,data)
        costs.append(sums)
    cost = np.concatenate(costs,axis=2).reshape(24,len(stable.MASKS),-1)
    alternatives = (cost[:,1:]-cost[:,:1]).reshape(24*(len(stable.MASKS)-1),-1)
    allowance = -cost[:,0].sum(0)
    if allowance.min()>=-1e-10:
        return np.zeros(24,int)
    if cost.min(axis=1).sum(axis=0).max()>1e-9:
        return None
    width = len(stable.MASKS)-1
    res = milp(np.ones(24*width),integrality=np.ones(24*width),bounds=Bounds(0,1),
               constraints=[LinearConstraint(np.repeat(np.eye(24),width,axis=1),-np.inf,1),
                            LinearConstraint(alternatives.T,-np.inf,allowance)], options={"mip_rel_gap":0.})
    if res.status==2:
        return None
    assert res.success,res.message
    selected=np.rint(res.x).reshape(24,width).astype(int)
    assert (selected.sum(axis=1)<=1).all()
    ids=selected @ np.arange(1,width+1)
    assert cost[np.arange(24),ids].sum(0).max()<=1e-8
    return ids


def measure(cell, selected):
    delta=cell.delta[np.arange(len(selected)),selected].mean(0)
    savings=-100*delta[:,0]/cell.air_base
    passed=(savings>=.5-1e-8) & (delta[:,1:]<=stable.LIMIT[1:]+1e-8).all(axis=1)
    return delta,savings,passed


def run(root,seed):
    directory=root/"e444_two_sensor_flow"/f"s{seed}"
    axis=pd.read_csv(root/"e439_direct_flow_rule"/f"s{seed}"/"rules.csv",float_precision="round_trip").query("method=='sensor'")
    proj=pd.read_csv(directory/"rules.csv",float_precision="round_trip",keep_default_na=False)
    prior=pd.read_csv(directory/"metrics.csv").set_index(["stage","world","method","correction","end"])
    flags,metrics,witness=[],[],[]
    for stage in stable.STAGES:
        cells=[stable.load(root,seed,stage,w) for w in stable.WORLDS]
        n=len(cells[0].day)
        rows=np.arange(n)
        for method,table in (("axis",axis),("projection",proj)):
            frozen=table.query("stage==@stage").set_index("day")
            menus,groups,actual=zip(*(partition(c,frozen,method) for c in cells))
            np.testing.assert_array_equal(menus[0],menus[1])
            subset=[replace(c,contributions=c.contributions[rows[:,None],m]) for c,m in zip(cells,menus)]
            for w,c,ids in zip(stable.WORLDS,cells,actual):
                with np.load(directory/f"{stage}_{w}_{method}.npz") as trace:
                    np.testing.assert_array_equal(stable.MASKS[ids],trace["mask"])
                d,pct,ok=measure(c,ids)
                for j,key in enumerate(stable.CONDITIONS):
                    row=prior.loc[stage,w,method,("carry" if j==0 else key),(95 if j==0 else 120)]
                    np.testing.assert_allclose([*d[j],pct[j]],row[["air","nh","do","mean_nh4","saving_pct"]].to_numpy(float),rtol=0,atol=1e-8)
                    assert row.half==ok[j]
            for boundary in ("carry","all"):
                robust=boundary=="all"
                view=slice(None) if robust else slice(2)
                paired,_=assignment(subset,0,1,robust)
                independent=[paired,paired] if paired is not None else [assignment([c],0,1,robust)[0] for c in subset]
                actions=leaf_solution(cells,groups,robust)
                solutions={"actual":actual,
                           "menu_paired":None if paired is None else [m[rows,paired] for m in menus],
                           "menu_free":None if any(v is None for v in independent) else [m[rows,v] for m,v in zip(menus,independent)],
                           "partition":None if actions is None else [actions[g] for g in groups]}
                success={}
                for mode,plans in solutions.items():
                    tag=dict(seed=seed,stage=stage,method=method,boundary=boundary,mode=mode)
                    feasible=plans is not None
                    if plans is not None:
                        for w,c,ids in zip(stable.WORLDS,cells,plans):
                            delta,saving,ok=measure(c,ids)
                            feasible &= ok[view].all()
                            witness.append(dict(**tag,world=w,masks=",".join(map(str,stable.MASKS[ids]))))
                            for j,endpoint in enumerate(stable.CONDITIONS):
                                metrics.append(dict(**tag,world=w,endpoint=endpoint,saving_pct=saving[j],half=ok[j],
                                                    **dict(zip(("air","nh","do","mean_nh4"),delta[j]))))
                        if mode!="actual":
                            assert feasible
                    flags.append(dict(**tag,feasible=feasible))
                    success[mode]=feasible
                assert success["actual"]<=success["partition"] and success["actual"]<=success["menu_free"]
                assert success["menu_paired"]<=success["menu_free"]
    out=root/PROJECT/f"s{seed}"
    out.mkdir(parents=True,exist_ok=True)
    for name,table in (("bounds",flags),("metrics",metrics),("witness",witness)):
        pd.DataFrame(table).to_csv(out/f"{name}.csv",index=False)
    print(seed,"completed both repairs and reproduced executed policies",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a=p.parse_args()
    if a.seed is None:
        for name in ("bounds","metrics","witness"):
            t=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            t.to_csv(HERE/f"{name}.csv",index=False)
            if name=="bounds":
                t.pivot(index=["seed","method","boundary","mode"],columns="stage",values="feasible").to_csv(HERE/"by_seed.csv")
    else:
        run(a.root,a.seed)
