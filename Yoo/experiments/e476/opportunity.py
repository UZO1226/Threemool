"""Evaluate calendar-level opportunities to change guarded magnitude or nominal sequence."""
import argparse
import importlib.util
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e474"))
import deletions

info = deletions.info
spec = importlib.util.spec_from_file_location("physical_opportunity", HERE.parent/"e341"/"capacity.py")
capacity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capacity)

PROJECT = "e476_magnitude_opportunities"
DOSES = ("full", "half_cut", "half_raise", "half_both")
LABELS = [f"mask_{i}" for i in range(16)] + list(DOSES)
PRIMARY = {"magnitude": list(range(16,20)), "sequence": list(info.MASKS),
           "combined": [*info.MASKS,17,18,19]}
MENUS = dict(PRIMARY)
for extra in combinations((7,11,13,14),3):
    MENUS["extra_"+"_".join(map(str,extra))] = [*info.MASKS,*extra]


def read(root, seed, stage, world, dose_project="e475_directional_pi_magnitude"):
    prefix = f"{stage}_{world}"
    folder = f"s{seed}"
    case = list(info.read(root,seed,stage,world))
    with np.load(root/"e416_four_flow_choices"/folder/(prefix+".npz")) as tree:
        arms = list(tree["paths"])
    for dose in DOSES:
        with np.load(root/dose_project/folder/f"{prefix}_{dose}.npz") as data:
            for k, v in zip(("day","member","code"),case[:3]):
                np.testing.assert_array_equal(data[k],v)
            arms.append(data["trace"])
            if dose == "full":
                np.testing.assert_array_equal(arms[-1],np.stack(arms[:16])[data["mask"],np.arange(len(data["mask"]))])
                for d in np.unique(case[0]):
                    assert len(np.unique(data["mask"][case[0]==d]))==1
                chosen = data["mask"]
            else:
                np.testing.assert_array_equal(data["mask"],chosen)
    case[5] = np.stack(arms)
    return case, chosen


def run(root, seed, smoke, *, dose_project="e475_directional_pi_magnitude", project=PROJECT):
    prior = pd.read_csv(HERE.parent/"e474"/"bounds.csv").set_index(["seed","stage","budget"])
    bounds, witnesses, metrics = [], [], []
    for stage in (("fit",) if smoke else info.assign.STAGES):
        inputs = [read(root,seed,stage,w,dose_project) for w in info.assign.WORLDS]
        np.testing.assert_array_equal(inputs[0][1],inputs[1][1])
        cases = [c for c, _ in inputs]
        dates, ids, change, off = deletions.daily_data(cases)
        missing, costs = deletions.scenarios(change,off)
        for name, menu in MENUS.items():
            lookup = np.asarray(menu)
            full = costs[0][:,lookup]
            relax, best, selected = capacity.optimize(full)
            passes = best is not None and best>=.5-1e-8
            independent = info.feasible(full,False)
            assert (independent is not None) == passes
            ctx = dict(seed=seed,stage=stage,menu=name)
            bounds.append(dict(**ctx,budget=0,candidates=len(lookup),safe=best is not None,
                               passed=passes,best_min_pct=best,relaxed_min_pct=relax))
            if selected is not None:
                decision = lookup[selected]
                total = costs[0][np.arange(len(dates)), decision].sum(0)
                deletions.verify(cases,ids,decision,(),total)
                witnesses.extend(dict(**ctx,budget=0,day=d,arm=LABELS[k]) for d,k in zip(dates,decision))
                for j,(w,end) in enumerate((w,e) for w in info.assign.WORLDS for e in (95,120)):
                    metrics.append(dict(**ctx,world=w,end=end,saving_pct=-total[j,0],nh=total[j,1],
                                        do=total[j,2],mean_nh4=total[j,3]))
            if name=="sequence":
                assert passes == prior.loc[(seed,stage,0),"passed"]
            if name not in PRIMARY:
                continue
            all_subsets = np.concatenate([c[:,lookup] for c in costs],axis=2)
            same = info.feasible(all_subsets,False)
            robust = same is not None
            if not robust:
                same = info.feasible(all_subsets,True)
            if name=="sequence":
                assert robust == prior.loc[(seed,stage,2),"passed"]
            bounds.append(dict(**ctx,budget=2,candidates=len(lookup),safe=same is not None,
                               passed=robust,best_min_pct=np.nan,relaxed_min_pct=np.nan))
            if same is not None:
                decision = lookup[same]
                witnesses.extend(dict(**ctx,budget=2,day=d,arm=LABELS[k]) for d,k in zip(dates,decision))
                for omit,c in zip(missing,costs):
                    total = c[np.arange(len(dates)),decision].sum(0)
                    deletions.verify(cases,ids,decision,omit,total)
                    assert (total[:,1:]<=info.LIMIT[1:]+1e-8).all()
                    if robust:
                        assert (total[:,0]<=-.5+1e-8).all()
        current = {r["menu"]: r for r in bounds if r["stage"]==stage and r["budget"]==0}
        for method in ("sequence","magnitude"):
            if current[method]["safe"]:
                assert current["combined"]["best_min_pct"]>=current[method]["best_min_pct"]-1e-7
        print(seed,stage,"all menus verified",flush=True)
    if not smoke:
        folder = root/project/f"s{seed}"
        folder.mkdir(exist_ok=True,parents=True)
        for name,rows in (("bounds",bounds),("witness",witnesses),("metrics",metrics)):
            pd.DataFrame(rows).to_csv(folder/f"{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        for name in ("bounds","witness","metrics"):
            pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)]).to_csv(
                HERE/f"{name}.csv",index=False)
    else:
        run(a.root,a.seed,a.smoke)
