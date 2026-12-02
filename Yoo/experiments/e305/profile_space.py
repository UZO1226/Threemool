"""Find and physically replay optimal schedules within date-matched action sets."""
import argparse
from itertools import product
from pathlib import Path
import sys
import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP/"e295"))
from period_proposals import WORLDS, by_date, optimize, read_tables, save_complete
from prescribe import HistoricalStudy, baseline, check_path, options, physical_run

PROJECT = "e305_profile_opportunity"
POOLS = ("timing_only", "profiles_same_slot", "profiles_and_timing", "may_cancel")


def masks(codes):
    base = np.asarray(codes, dtype=int)
    assert ((0<=base)&(base<22)).all()
    n = len(base)
    sets = {k:np.zeros((n,22),bool) for k in POOLS}
    for i,code in enumerate(base):
        if code == 0:
            for a in sets.values():
                a[i,0] = True
            continue
        slot = (code-1)//3
        times = [slot,slot+1] if 1<=slot<=5 else [slot]
        for t in times:
            sets["timing_only"][i,code+3*(t-slot)] = True
            sets["profiles_and_timing"][i,1+3*t:4+3*t] = True
        sets["profiles_same_slot"][i,1+3*slot:4+3*slot] = True
    sets["may_cancel"] = sets["profiles_and_timing"].copy()
    sets["may_cancel"][:,0] = True
    return sets


def probe():
    a = masks([0,3,5,19])
    assert [np.flatnonzero(row).tolist() for row in a["timing_only"]] == [[0],[3],[5,8],[19]]
    assert np.flatnonzero(a["profiles_and_timing"][2]).tolist()==list(range(4,10))
    assert np.flatnonzero(a["may_cancel"][2]).tolist()==[0,*range(4,10)]
    rng = np.random.default_rng(305)
    cost = rng.integers(-5,6,size=(2,4,22,4)).astype(float)
    cost[..., 0] -= 20
    cost[:,:,:,3] *= .025
    cost[:,:,0] = 0
    volume = np.full((2,4),100.)
    for pool, allowed in a.items():
        candidates=[]
        for ids in product(*[np.flatnonzero(row) for row in allowed]):
            v=cost[:,np.arange(4),list(ids)].mean(axis=1)
            if (v[:,1:] <= [0.,0.,.05]).all():
                candidates.append(v[:,0].min())
        outcome=optimize(cost,volume,allowed,allow_forced=True)
        if candidates:
            assert outcome is not None
            np.testing.assert_allclose(outcome[3],max(candidates),atol=1e-9)
        else:
            assert outcome is None
    forced=a["timing_only"]
    cost[:,:,:,1:]=0.
    assert optimize(cost,volume,forced,allow_forced=True)[3]<0
    cost[:,:,1:,1]=1
    assert optimize(cost,volume,forced,allow_forced=True) is None


def replay_optimum(study, root, seed, stage, pool, tables, ids, pct, water):
    for w,world in enumerate(WORLDS):
        tracefile=physical_run(study,stage,world,pool,None,np.repeat(ids,5))
        base=baseline(root,seed,stage,world)
        with np.load(tracefile) as trace:
            actual=check_path(trace,tables[w],base,options(tables[w]["delta"]))
            np.testing.assert_array_equal(actual,np.repeat(ids,5))
            f,h,o=trace["air"],trace["nh4"],trace["max_do"]
            measured=[100*(1-f.sum()/base["air"].sum()),15*((h>4).sum()-(base["nh4"]>4).sum())/len(h),
                      15*((o>2).sum()-(base["max_do"]>2).sum())/len(o),h.mean()-base["nh4"].mean()]
            np.testing.assert_allclose(measured,[pct[w],*water[w]],atol=1e-9,rtol=0)


def run(root, seed, stage):
    study=HistoricalStudy(seed,root/PROJECT)
    tables=read_tables(root,seed,stage,False)
    grouped=by_date(tables)
    days,cost,volume=[grouped[k] for k in ("day","cost","volume")]
    np.testing.assert_array_equal(days, study.dates[stage])
    anchor=[]
    for world in WORLDS:
        with np.load(root/"e302_load_crossing"/f"s{seed}"/stage/world/"load.npz") as prev:
            np.testing.assert_array_equal(prev["day"],np.repeat(days,5))
            base=prev["code"][::5]
            np.testing.assert_array_equal(prev["code"],np.repeat(base,5))
            anchor.append(base)
    np.testing.assert_array_equal(*anchor)
    known=pd.read_csv(root/"e304_matched_delay"/"fit_check_bound.csv").set_index(["seed","stage"]).loc[seed,stage]
    rows,calendar=[],[]
    bounds={}
    for pool,allowed in masks(anchor[0]).items():
        solution=optimize(cost,volume,allowed,allow_forced=True)
        possible=solution is not None
        if pool=="timing_only":
            assert possible==(known.water_feasible>0)
        row=dict(seed=seed,stage=stage,pool=pool,feasible=possible,best_common_pct=np.nan,passed=False,
                 raw_pct=np.nan,refit_pct=np.nan)
        if possible:
            ids,pct,water,bound=solution
            np.testing.assert_array_equal(allowed[np.arange(len(days)),ids],True)
            if pool=="timing_only":
                np.testing.assert_allclose(bound,known.best_common_pct,atol=1e-7)
            replay_optimum(study, root, seed, stage, pool, tables, ids, pct, water)
            row.update(best_common_pct=pct.min(),raw_pct=pct[0],refit_pct=pct[1],passed=bool(pct.min()>0))
            calendar.extend(dict(seed=seed,stage=stage,pool=pool,day=d,anchor=int(a),selected=int(i))
                            for d,a,i in zip(days,anchor[0],ids,strict=True))
        rows.append(row)
        bounds[pool]=row["best_common_pct"] if possible else -np.inf
    for narrow,wide in (("timing_only","profiles_and_timing"),("profiles_same_slot","profiles_and_timing"),
                        ("profiles_and_timing","may_cancel")):
        assert bounds[narrow]<=bounds[wide]+1e-7
    save_complete(pd.DataFrame(rows),study.out/f"{stage}_bounds.csv")
    save_complete(pd.DataFrame(calendar),study.out/f"{stage}_witnesses.csv")
    return pd.DataFrame(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    args=p.parse_args()
    probe()
    if args.seed is not None:
        for stage in ("fit","check"):
            print(run(args.root,args.seed,stage).to_string(index=False),flush=True)
    else:
        out=args.root/PROJECT
        for kind in ("bounds","witnesses"):
            frame=pd.concat([pd.read_csv(out/f"s{s}"/f"{stage}_{kind}.csv")
                             for s in range(10,15) for stage in ("fit","check")],ignore_index=True)
            save_complete(frame,out/f"historical_{kind}.csv")
        m=pd.read_csv(out/"historical_bounds.csv")
        assert len(m)==40 and not m.duplicated(["seed","stage","pool"]).any()
        flags=m.pivot(index=["pool","seed"],columns="stage",values="passed")
        flags["both"]=flags.all(axis=1)
        verdict=flags.groupby(level="pool").sum()
        save_complete(verdict.reset_index(),out/"historical_verdict.csv")
        print(verdict.to_string(),flush=True)
