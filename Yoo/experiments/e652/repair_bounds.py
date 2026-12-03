"""Locate the control decision a perfect routing rule would have to repair."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parent/"e650"))
from e650 import combined_options as opt
from e650.check_paired import substitute

policy, first = opt.policy, opt.first
MENUS = {"recovery":[0,1], "first":[0,1,2,3,4], "second":[0,1,5,6], "both":list(range(13))}


def repairs(arm):
    return np.column_stack([arm,np.full_like(arm,9),
                            *(2*p + arm%2 for p in range(3)),
                            *(2*(arm//2) + b for b in range(2)),
                            *(np.full_like(arm,j) for j in range(6))])


def run(root,pilot):
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    feedback = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    logs = pd.read_csv(HERE.parent/"e651/decisions.csv").query("width==6").groupby(policy.KEY)
    baseline = pd.read_csv(HERE.parent/"e651/metrics.csv").query("width==6 and method=='sensor'").set_index(policy.KEY+["end"])
    bounds, actions, metrics = [], [], []
    for seed in ([11] if pilot else range(10,15)):
        for stage in ("fit","check"):
            terms, raw_terms, changed, worlds = [], [], [], []
            row = np.arange(60)
            for world in ("raw","refit"):
                key = seed,stage,world
                day,member,paths,off,cost,_ = opt.cell(root,key,calendar,feedback)
                if worlds:
                    np.testing.assert_array_equal(day,worlds[0][0])
                    np.testing.assert_array_equal(member,worlds[0][1])
                idx = pd.MultiIndex.from_arrays([day,member],names=policy.ID)
                arm = logs.get_group(key).set_index(policy.ID).loc[idx].arm.to_numpy()
                menu = repairs(arm)
                assert (menu[:,2:5]%2 == arm[:,None]%2).all()
                assert (menu[:,5:7]//2 == arm[:,None]//2).all()
                flows = paths[menu,row[:,None],:,0]
                changed.append((flows!=flows[:,:1]).any(axis=2))
                terms.append(cost[row[:,None],menu].reshape(60,13,-1))
                for end in first.ENDS:
                    neutral = first.costs(off,end)
                    physical = np.stack([first.costs(p,end) for p in paths],axis=1)
                    delta = physical[row[:,None],menu]-neutral[:,None]
                    np.testing.assert_allclose(delta[:,0].mean(axis=0),baseline.loc[(*key,end),first.FIELDS].to_numpy(float),atol=1e-8)
                    delta[...,0] *= 100/neutral[:,0].mean()
                    raw_terms.append(delta/len(day))
                worlds.append((day,member,menu,paths,off,world))
            cost = np.concatenate(terms,axis=2)
            audit = np.concatenate(raw_terms,axis=2)
            np.testing.assert_allclose(audit,cost,atol=1e-10)
            penalty = np.logical_or.reduce(changed)
            feasible = {}
            for name,ids in MENUS.items():
                tag = dict(seed=seed,stage=stage,menu=name)
                selection,n = first.prefix.omissions.solve(cost[:,ids],penalty[:,ids])
                check = substitute(audit[:,ids],penalty[:,ids])
                ok = selection is not None
                assert (check is not None)==ok and (not ok or n==check)
                feasible[name] = ok
                bounds.append(tag|dict(possible=ok,minimum=int(n) if ok else None))
                if not ok:
                    continue
                selected = np.array(ids)[selection]
                assert penalty[row,selected].sum()==n
                for day,member,menu,paths,off,world in worlds:
                    arm = menu[row,selected]
                    actions.extend(tag|dict(day=d,member=m,world=world,edit=s,program=a) for d,m,s,a in zip(day,member,selected,arm))
                    for end in first.ENDS:
                        base = first.costs(off,end).mean(axis=0)
                        diff = first.costs(paths[arm,row],end).mean(axis=0)-base
                        saving = -100*diff[0]/base[0]
                        assert saving>=.5-1e-8 and (diff[1:]<=policy.LIMIT[1:]+1e-8).all()
                        metrics.append(tag|dict(world=world,end=end,saving=saving)|dict(zip(first.FIELDS,diff)))
            assert feasible["both"] and all(feasible["recovery"]<=feasible[k] for k in ("first","second"))
    table = pd.DataFrame(bounds)
    seeds = table.pivot(index=["menu","seed"],columns="stage",values="possible")
    seeds["joint"] = seeds.all(axis=1)
    print(seeds.groupby("menu").sum())
    if not pilot:
        for name,records in (("bounds",bounds),("by_seed",seeds.reset_index()),("metrics",metrics),("choices",actions)):
            pd.DataFrame(records).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.root,args.pilot)
