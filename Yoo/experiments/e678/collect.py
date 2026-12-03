"""Replay reached donor states where Park permits only one early supply."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e666 import all_prefixes as native

pi = native.pi
PROJECT = "e678_unique_prefix_donors"


def simulate(study, world, dates, code, high, correct, following=None):
    start = np.where(code, 12+6*((code-1)//3), 200)
    widths = np.full((len(code),2),np.nan)
    sign = np.zeros(len(code))

    def target(t,obs,history,base,goal):
        since = t-start-5
        fork = since==0
        sign[fork] = np.sign(obs[fork,0].astype(float)-native.endpoint.SETPOINT)
        goal[since>=0] = base[since>=0]
        active = correct & (since>=0) & (since<native.endpoint.STEPS)
        goal[active] = np.clip(base[active]+pi.LIMIT*sign[active],0,pi.AIR_MAX)
        return goal

    def choose(t,obs,history,base,goal,candidate,accepted):
        delta = t-start
        supply = np.where(accepted,candidate,base)
        for j in (0,1):
            at = delta==2+j
            widths[at,j] = np.abs(supply[at]-base[at])
        smaller = candidate<base
        early = ((delta==0)|(delta==2)|(delta==3)) & smaller
        second = (delta==4) & ((candidate>base) if high else smaller)
        return early | second | (delta>=5)

    trace,_ = pi.simulate(study,world,dates,code,"both",initial_pulse=False,
                          recovery_switch=choose,flow_target=target,following=following)
    assert np.isfinite(widths[code>0]).all() and np.isfinite(trace).all()
    return trace,widths


def four(study,world,batch,code,following=None):
    release,width = simulate(study,world,batch,code,False,False,following)
    use = (width==0).all(axis=1) & (code>0)
    traces = [release[use]]
    if use.any():
        for high,correct in ((False,True),(True,False),(True,True)):
            trial,check = simulate(study,world,batch,code,high,correct,following)
            np.testing.assert_array_equal(check,width)
            traces.append(trial[use])
    else:
        traces *= 4
    return width,use,np.stack(traces)


def pilot_check(root,study,seed):
    logs = native.reached.logs()
    for world in ("raw","refit"):
        key = seed,"fit",world
        days,member,code,_,off,raw,_ = native.sources(root,key,logs)
        batch = study.dates["fit"]
        np.testing.assert_array_equal(days,np.repeat(batch,5))
        replay,_ = pi.simulate(study,world,batch,np.zeros_like(code),"both",initial_pulse=False)
        np.testing.assert_array_equal(replay,off)
        width,use,paths = four(study,world,batch,code)
        assert use.any()
        idx = np.flatnonzero(code)
        with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"fit_{world}.npz") as f:
            a = f["actions"]
            np.testing.assert_array_equal(width[idx],(a[:2,idx,1]-a[:2,idx,0]).T)
        with np.load(root/native.PROJECT/f"s{seed}"/f"fit_{world}.npz") as f:
            expected = np.stack([raw,f["traces"]],axis=1).reshape(12,*off.shape)
        np.testing.assert_array_equal(np.tile(paths,(3,1,1,1)),expected[:,use])
        print(seed,world,use.sum(),"native 12 paths matched",flush=True)


def collect(root,study,seed):
    calendar = pd.read_csv(HERE.parent/"e677/calendar.csv").query("seed==@seed").set_index("day").code
    for world in ("raw","refit"):
        folder = root/"e380_action_values"/f"s{seed}"/world
        groups = defaultdict(list)
        for day in calendar.index:
            with np.load(folder/f"{day}.npz") as f:
                groups[tuple(f["batch"])].append(day)
        archive = {}
        for path in (root/"e422_frozen_flow_branches"/f"s{seed}"/world).glob("batch_*.npz"):
            with np.load(path) as f:
                days,member,off = f["day"],f["member"],f["neutral"]
            for day in np.unique(days):
                rows = days==day
                np.testing.assert_array_equal(member[rows],np.arange(5))
                archive[day] = off[rows]
        dest = study.out/world
        dest.mkdir(exist_ok=True)
        for j,(batch,requested) in enumerate(sorted(groups.items())):
            out = dest/f"batch_{j}.npz"
            days = np.repeat(batch,5)
            members = np.tile(np.arange(5),len(batch))
            valid = np.isin(days,requested)
            code = np.array([calendar[d] if d in requested else 0 for d in days])
            following = {d:str(np.datetime64(d)+np.timedelta64(1,"D")) if d in archive else d for d in batch}
            if not out.exists():
                neutral,_ = pi.simulate(study,world,batch,np.zeros_like(code),"both",
                                        initial_pulse=False,following=following)
                for d in requested:
                    np.testing.assert_array_equal(neutral[days==d],archive[d])
                width,use,paths = four(study,world,batch,code,following)
                assert valid[use].all()
                pi.publish(out,day=days[valid],member=members[valid],code=code[valid],width=width[valid],
                           eligible=use[valid],neutral=neutral[valid],traces=paths)
            with np.load(out) as f:
                np.testing.assert_array_equal(f["day"],days[valid])
                np.testing.assert_array_equal(f["member"],members[valid])
                np.testing.assert_array_equal(f["code"],code[valid])
                use = (f["width"]==0).all(axis=1) & (code[valid]>0)
                np.testing.assert_array_equal(use,f["eligible"])
                assert f["traces"].shape == (4,use.sum(),120,3)
                for d in requested:
                    np.testing.assert_array_equal(f["neutral"][f["day"]==d],archive[d])
            print(seed,world,j,len(requested),use.sum(),"additional dates, eligible paths",flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,required=True,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    study=pi.HistoricalStudy(a.seed,a.root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    if a.pilot:
        pilot_check(a.root,study,a.seed)
    else:
        collect(a.root,study,a.seed)
