"""Bound the value of turning on ammonia feedback at the frozen recovery time."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e355"))
import strength
spec=importlib.util.spec_from_file_location("recovery_scores",HERE.parent/"e363/report.py")
scores=importlib.util.module_from_spec(spec)
spec.loader.exec_module(scores)
capacity=strength.capacity


def evaluate(root,seed,stage,pulse,tables):
    key=dict(seed=seed,stage=stage,pulse=pulse)
    cells={}
    for world in ("raw","refit"):
        cell=Path(f"s{seed}")/stage/world
        day,member,traces=scores.read_cell(root,cell)
        names=("pulse","combined") if pulse else ("neutral","recovery")
        pair=np.stack([traces[arm] for arm in names])
        with np.load(root/"e325_overnight"/cell/"interleaved.npz") as f:
            codes=f["code"]
        stop=np.where(codes>0,6*((codes-1)//3)+12,120)
        prefix=np.arange(120)<stop[:,None]
        np.testing.assert_array_equal(pair[0][prefix],pair[1][prefix])
        assert len(set(zip(day,member)))==60
        cells[world]=(day,member,pair,traces["neutral"],capacity.contributions(pair,traces["neutral"]))
    capacity.evaluate(cells,"calendar",key,tables)
    n,count,best=strength.enumerate_dates(cells)
    row=tables[0][-1]
    assert row["feasible"]==np.isfinite(best)
    if row["feasible"]:
        np.testing.assert_allclose(row["exact"],best,atol=1e-7,rtol=0)
    capacity.evaluate(cells,"paired_member",key,tables)
    for world,cell in cells.items():
        capacity.evaluate({world:cell},"free",key,tables)
    return dict(**key,dates=n,calendars=count,best=best if np.isfinite(best) else np.nan)


def run(root):
    capacity.test_solver()
    tables=([],[],[],[])
    enumerations=[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for pulse in (True,False):
                enumerations.append(evaluate(root,seed,stage,pulse,tables))
            print(seed,stage,"verified",flush=True)
    bounds,witness,metrics,minima=map(pd.DataFrame,tables)
    seeds=bounds.groupby(["pulse","seed","stage","mode"]).agg(feasible=("feasible","all"),half=("half","all"),
        positive=("positive","all"),worst=("exact","min")).reset_index()
    seeds.loc[~seeds.feasible,"worst"]=np.nan
    ranked=seeds.pivot(index=["pulse","seed","stage"],columns="mode",values="worst").fillna(-np.inf)
    assert (ranked.calendar<=ranked.paired_member+1e-7).all() and (ranked.paired_member<=ranked.free+1e-7).all()
    assert seeds.loc[~seeds.pulse,"feasible"].all()
    for name,data in (("bounds",bounds),("by_seed",seeds),("witness",witness),("metrics",metrics),
                      ("minima",minima),("enumerated",pd.DataFrame(enumerations))):
        data.to_csv(HERE/(name+".csv"),index=False)
    print(seeds.groupby(["pulse","mode","seed"]).half.all().groupby(["pulse","mode"]).sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
