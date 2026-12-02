"""Bound a continuation decision after an identical 90-minute feedback probe."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e364"))
import opportunity as old
capacity=old.capacity


def evaluate(root,seed,stage):
    branches={}
    for world in ("raw","refit"):
        cell=Path(f"s{seed}")/stage/world
        day,member,traces=old.scores.read_cell(root,cell)
        with np.load(root/"e369_timed_recovery"/cell/"timed.npz") as f:
            np.testing.assert_array_equal(day,f["day"])
            np.testing.assert_array_equal(member,f["member"])
            timed,codes=f["trace"],f["code"]
        with np.load(root/"e363_recovery_only"/cell/"recovery.npz") as f:
            np.testing.assert_array_equal(codes,f["code"])
        stop=np.where(codes>0,6*((codes-1)//3)+12,120)
        before=np.arange(120)<stop[:,None]
        through_probe=np.arange(120)<stop[:,None]+6
        np.testing.assert_array_equal(timed[through_probe],traces["recovery"][through_probe])
        np.testing.assert_array_equal(timed[before],traces["neutral"][before])
        branches[world]=(day,member,timed,traces["recovery"],traces["neutral"])
    tables=([],[],[],[])
    enumeration=[]
    for menu in ("probe","optional"):
        key=dict(seed=seed,stage=stage,menu=menu)
        cells={}
        for world,(day,member,timed,full,neutral) in branches.items():
            paths=np.stack((timed,full) if menu=="probe" else (timed,full,neutral))
            cells[world]=(day,member,paths,neutral,capacity.contributions(paths,neutral))
        capacity.evaluate(cells,"calendar",key,tables)
        n,count,best=old.strength.enumerate_dates(cells)
        row=tables[0][-1]
        assert np.isfinite(best)==row["feasible"]
        if row["feasible"]:
            np.testing.assert_allclose(row["exact"],best,rtol=0,atol=1e-7)
        enumeration.append(dict(**key,days=n,schedules=count,best=best if np.isfinite(best) else np.nan))
        capacity.evaluate(cells,"paired_member",key,tables)
        for world,cell in cells.items():
            capacity.evaluate({world:cell},"free",key,tables)
    return tables,enumeration


def run(root):
    capacity.test_solver()
    tables=([],[],[],[])
    enums=[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            rows,counts=evaluate(root,seed,stage)
            for target,each in zip(tables,rows):
                target.extend(each)
            enums.extend(counts)
            print(seed,stage,"verified",flush=True)
    bounds,witness,metrics,minima=map(pd.DataFrame,tables)
    keys=["seed","stage","mode","worlds"]
    extra=bounds.query("menu=='optional'").set_index(keys).exact.sort_index().fillna(-np.inf)
    baseline=pd.read_csv(old.HERE/"bounds.csv").query("not pulse")
    for prior in (bounds.query("menu=='probe'"),baseline):
        paired=prior.set_index(keys).exact.sort_index().fillna(-np.inf)
        assert paired.index.equals(extra.index) and (extra+1e-7>=paired).all()
    seeds=bounds.groupby(["seed","stage","mode","menu"]).agg(half=("half","all"),feasible=("feasible","all"),
        worst=("exact","min")).reset_index()
    seeds.loc[~seeds.feasible,"worst"]=np.nan
    ranks=seeds.pivot(index=["seed","stage","menu"],columns="mode",values="worst").fillna(-np.inf)
    assert (ranks.calendar<=ranks.paired_member+1e-7).all() and (ranks.paired_member<=ranks.free+1e-7).all()
    witness["policy"]=witness.action.map({0:"timed",1:"continue",2:"skip"})
    for name,rows in (("bounds",bounds),("witness",witness),("metrics",metrics),("minima",minima),
                      ("by_seed",seeds),("enumerated",pd.DataFrame(enums))):
        rows.to_csv(HERE/(name+".csv"),index=False)
    print(seeds.groupby(["menu","mode","seed"]).half.all().groupby(["menu","mode"]).sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
