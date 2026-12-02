"""Compute two-horizon capacity at the first archived recovery-correction event."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e341"))
import capacity

SETS = {"raise_only":(0,1), "lower_only":(0,2), "either":(0,1,2)}
ARMS = ("hold","raise","lower")
KEYS = ("air","nh4","max_do")


def load(root, seed, stage, world):
    cell = Path(f"s{seed}")/stage/world
    old = root/"e325_overnight"/cell
    with np.load(old/"interleaved.npz") as base, np.load(old/"neutral.npz") as neutral_file:
        day, member, code = (base[k] for k in ("day","member","code"))
        np.testing.assert_array_equal(day, neutral_file["day"])
        np.testing.assert_array_equal(member, neutral_file["member"])
        hold, neutral = [np.stack([f[k] for k in KEYS],axis=-1) for f in (base,neutral_file)]
    paths = [hold]
    for arm in ARMS[1:]:
        with np.load(root/"e348_preempt_recovery"/cell/(arm+".npz")) as f:
            for k,v in (("day",day),("member",member),("code",code)):
                np.testing.assert_array_equal(f[k],v)
            if arm=="raise":
                steps=f["step"]
            np.testing.assert_array_equal(steps,f["step"])
            path=f["trace"]
        prefix=(np.arange(120)<steps[:,None])|(steps[:,None]<0)
        np.testing.assert_array_equal(path[prefix],hold[prefix])
        paths.append(path)
    paths=np.stack(paths)
    return day,member,steps,paths,neutral


def exhaustive(paths, neutral, active):
    # Independently aggregate physical values before enumerating the changed rows.
    measures=np.stack([capacity.report.physical(paths,end) for end in capacity.ENDS],axis=2)
    base=np.stack([capacity.report.physical(neutral,end).mean(axis=0) for end in capacity.ENDS])
    fixed=measures[0,~active].sum(axis=0)
    rows=np.flatnonzero(active)
    best=None
    for choices in product(range(len(paths)), repeat=len(rows)):
        total=(fixed+measures[np.asarray(choices,dtype=int),rows].sum(axis=0))/len(active)
        delta=total-base
        if (delta[:,1:]<=capacity.LIMIT[1:]+1e-10).all():
            score=(-100*delta[:,0]/base[:,0]).min()
            best=score if best is None else max(best,score)
    return best


def cell(root, seed, stage, world, tables, cases):
    bounds,witness,metrics,minima,parts=tables
    day,member,steps,paths,neutral=load(root,seed,stage,world)
    active=steps>=0
    contribution=capacity.contributions(paths,neutral)
    for arm,i in (("raise",1),("lower",2)):
        for h,end in enumerate(capacity.ENDS):
            ref=cases.loc[(seed,stage,world,arm,"day" if end==95 else "total")]
            actual=contribution[:,i,h].sum(axis=0)
            np.testing.assert_allclose(actual,[-ref.saving_pct,ref.nh,ref.do,ref.mean_nh4],rtol=0,atol=1e-8)
    obtained={}
    for name,indices in SETS.items():
        costs=contribution[:,indices]
        subset=paths[list(indices)]
        data=(day,member,subset,neutral,costs)
        key=dict(seed=seed,stage=stage,option_set=name)
        start=len(witness)
        capacity.evaluate({world:data},"free",key,(bounds,witness,metrics,minima))
        for row in witness[start:]:
            row["choice"]=ARMS[indices[row["action"]]]
        current=bounds[-1]
        current["events"]=int(active.sum())
        if active.sum()<=8:
            best=exhaustive(subset,neutral,active)
            assert (best is None)==(current["exact"] is None)
            if best is not None:
                np.testing.assert_allclose(best,current["exact"],atol=1e-7,rtol=0)
        current["enumerated"]=active.sum()<=8
        obtained[name]=current["exact"] if current["feasible"] else -np.inf
        if name=="either":
            floor=costs[active].min(axis=1).sum(axis=0)
            fixed=costs[~active,0].sum(axis=0)
            for i,end in enumerate(capacity.ENDS):
                for j,m in enumerate(("air_change_pct","nh_minutes","do_minutes","mean_nh4")):
                    parts.append(dict(**key,world=world,end=end,measure=m,inactive=fixed[i,j],eligible_min=floor[i,j],
                                      minimum=fixed[i,j]+floor[i,j]))
            np.testing.assert_allclose(fixed+floor,costs.min(axis=1).sum(axis=0),atol=1e-9,rtol=0)
    assert max(obtained["raise_only"],obtained["lower_only"])<=obtained["either"]+1e-7


def run(root):
    capacity.test_solver()
    cases=pd.read_csv(HERE.parent/"e348/metrics.csv").set_index(["seed","stage","world","arm","horizon"])
    tables=([],[],[],[],[])
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                cell(root,seed,stage,world,tables,cases)
    for name, rows in zip(("bounds","witness","metrics","minima","floor_components"),tables):
        pd.DataFrame(rows).to_csv(HERE/(name+".csv"),index=False)
    frame=pd.DataFrame(tables[0])
    seed_verdict=frame.groupby(["option_set","seed","stage"])[["feasible","positive","half"]].all()
    seed_verdict.to_csv(HERE/"by_seed.csv")
    print(seed_verdict.groupby(["option_set","stage"]).sum())
    print(seed_verdict.groupby(["option_set","seed"]).all().groupby("option_set").sum())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
