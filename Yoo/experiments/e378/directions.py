"""Bound the value of separate permission for positive and negative PI corrections."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e364"))
import opportunity as old

MENUS = {"switch": ("off","both"), "add_cut": ("off","both","cut"),
         "add_raise": ("off","both","raise"), "required": ("both","cut","raise"),
         "all": ("off","cut","raise","both")}


def load(root, seed, stage, world):
    cell = Path(f"s{seed}") / stage / world
    day, member, traces = old.scores.read_cell(root,cell)
    arms = {"off":traces["neutral"]}
    codes = None
    for arm in ("both","cut","raise"):
        project, name = ("e369_timed_recovery","timed") if arm=="both" else ("e377_directional_trial",arm)
        with np.load(root/project/cell/(name+".npz")) as f:
            np.testing.assert_array_equal(f["day"],day)
            np.testing.assert_array_equal(f["member"],member)
            if codes is None:
                codes = f["code"]
            else:
                np.testing.assert_array_equal(f["code"],codes)
            arms[arm] = f["trace"]
    starts = np.where(codes>0,6*((codes-1)//3)+12,120)
    before = np.arange(120)<starts[:,None]
    for trace in arms.values():
        np.testing.assert_array_equal(trace[before],arms["off"][before])
    return day,member,codes,arms


def run(root, seeds, out):
    old.capacity.test_solver()
    tables = ([],[],[],[])
    enums = []
    for seed in seeds:
        for stage in ("fit","check"):
            archives = {w:load(root,seed,stage,w) for w in ("raw","refit")}
            np.testing.assert_array_equal(archives["raw"][2],archives["refit"][2])
            for menu, names in MENUS.items():
                key = dict(seed=seed,stage=stage,menu=menu)
                cells = {}
                for w,(day,member,_,arms) in archives.items():
                    paths=np.stack([arms[n] for n in names])
                    cells[w]=(day,member,paths,arms["off"],old.capacity.contributions(paths,arms["off"]))
                old.capacity.evaluate(cells,"calendar",key,tables)
                if menu=="switch":
                    n,count,best=old.strength.enumerate_dates(cells)
                    np.testing.assert_allclose(best,tables[0][-1]["exact"],rtol=0,atol=1e-7)
                    enums.append(dict(**key,active_dates=n,count=count,best=best))
                old.capacity.evaluate(cells,"paired_member",key,tables)
                for w,cell in cells.items():
                    old.capacity.evaluate({w:cell},"free",key,tables)
            print(seed,stage,"verified",flush=True)
    bounds,witness,metrics,minima=map(pd.DataFrame,tables)
    levels=bounds.pivot(index=["seed","stage","mode","worlds"],columns="menu",values="exact").fillna(-np.inf)
    for menu in ("add_cut","add_raise"):
        assert (levels[menu]+1e-7>=levels.switch).all() and (levels["all"]+1e-7>=levels[menu]).all()
    assert (levels["all"]+1e-7>=levels.required).all() and (levels.switch>=-1e-7).all()
    verdict=bounds.groupby(["seed","stage","mode","menu"]).agg(
        half=("half","all"), feasible=("feasible","all"), worst=("exact","min")).reset_index()
    verdict.loc[~verdict.feasible,"worst"]=np.nan
    scores=verdict.pivot(index=["seed","stage","menu"],columns="mode",values="worst").fillna(-np.inf)
    assert (scores.calendar<=scores.paired_member+1e-7).all() and (scores.paired_member<=scores.free+1e-7).all()
    witness["action_name"]=[MENUS[m][j] for m,j in zip(witness.menu,witness.action)]
    for name,data in (("bounds",bounds),("witness",witness),("metrics",metrics),("minima",minima),
                      ("by_seed",verdict),("enumerated",pd.DataFrame(enums))):
        data.to_csv(out/(name+".csv"),index=False)
    print(verdict.groupby(["menu","mode","seed"]).half.all().groupby(["menu","mode"]).sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--seeds",type=int,nargs="+",choices=range(10,15),default=list(range(10,15)))
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    if args.out.resolve()==HERE and sorted(args.seeds)!=list(range(10,15)):
        parser.error("Partial results require a separate output directory.")
    args.out.mkdir(parents=True,exist_ok=True)
    run(args.root,args.seeds,args.out)
