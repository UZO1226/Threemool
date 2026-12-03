"""Collect fixed-calendar training rollouts with natural and intervened initial plans."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e599 import support
from e496 import transfer
from e416 import branches
from e438.certificate import physical

part = support.part
late = part.late
PROJECT = "e600_calendar_rollouts"
STEP = 48


def blocks(path):
    with np.load(path) as f:
        frame = pd.DataFrame({k:f[k] for k in ("day","member","parent","natural","program")})
        frame[part.FIELDS] = f["x"]
        return frame,f["delta"],f["volume"]


def run(root,seed,pilot):
    study = late.tree.dose.pi.HistoricalStudy(seed,root/PROJECT)
    dates = [str(np.datetime64(d)+offset) for d in study.dates["fit"] for offset in (1,2)]
    assert set(pd.DatetimeIndex(dates).weekday)=={4,5}
    assert set(dates).isdisjoint(study.dates["fit"]+study.dates["check"])
    if pilot:
        dates = dates[:2]
    study.dates["calibration"] = dates
    days = np.repeat(dates,5)
    rr = np.arange(len(days))
    members = rr%5
    codes = np.full(len(days),1+3*((STEP-12)//6),int)
    t = np.full(len(rr),STEP+2)
    bank = transfer.Transfer(root,seed,study)
    observer = transfer.model.quality.observer(root)
    histories = [late.stump.History(root,seed,w) for w in late.tree.dose.pi.WORLDS]
    ds = np.array(dates,dtype="datetime64[D]")
    blocked = np.unique(np.r_[ds-1,ds,ds+1])

    @lru_cache(maxsize=None)
    def first(date,parent):
        samples = [h.sample(date,blocked,parent) for h in histories]
        old = late.tree.learn(samples,order=np.arange(24))["joint"]
        _,gate,_ = late.gate.fit(histories,date,blocked,parent,old)
        return old,gate

    stats = []
    for world in late.tree.dose.pi.WORLDS:
        actions = np.full((15,len(rr),5),np.nan)
        sensors = np.full((15,len(rr),11),np.nan)
        neutral,_ = branches.pi.simulate(study,world,dates,0*codes,"both",initial_pulse=False)
        paths = np.stack([branches.simulate_mask(study,world,dates,codes,m,actions,sensors) for m in range(15)])
        case = SimpleNamespace(day=days,member=members,code=codes,actions=actions,sensors=sensors,paths=paths,neutral=neutral)
        natural,trace,_,_ = bank.live(study,case,"calibration",world,observer,None,"close",None)
        np.testing.assert_array_equal(trace,paths[natural,rr])
        raw = late.stump.features(paths[0],rr,t,actions)
        base = np.stack([physical(neutral[:,:end]) for end in (95,120)],axis=1)
        cost = np.stack([physical(paths[:,:,:end]) for end in (95,120)],axis=2)
        records = []
        for parent in transfer.direct.IDS:
            program = np.zeros(len(rr),int)
            for date in ds:
                rows = np.flatnonzero(days==str(date))
                old,gate = first(date,int(parent))
                program[rows] = late.fixed_first(raw[rows],parent,old,gate)
            routes = np.stack([late.early.route(actions,rr,parent,rule) for rule in late.early.RULES])
            masks = routes[late.options(program),rr[:,None]]
            prefix = masks[:,0]%2
            np.testing.assert_array_equal(masks%2,np.broadcast_to(prefix[:,None],masks.shape))
            x = late.observed(paths,late.flow_gap(actions[1+prefix,rr]),rr,t+1,prefix)
            deltas = cost[masks,rr[:,None]]-base[:,None]
            records.append(dict(day=days,member=members,parent=np.full(len(rr),parent),natural=natural==parent,
                                program=program,x=x,volume=base[...,0],delta=deltas))
            if pilot and parent==transfer.direct.IDS[-1]:
                valid = late.early.live(study,world,dates,codes,np.full(len(rr),parent),late.early.RULES[0],
                                        chooser=lambda step,obs,log,base,candidate,accepted,rows:np.asarray(late.early.RULES)[program[rows]])
                np.testing.assert_array_equal(valid,paths[masks[:,0],rr])
        bundle = {k:np.concatenate([record[k] for record in records]) for k in records[0]}
        assert bundle["natural"].sum()==len(rr)
        if not pilot:
            dest = study.out/f"{world}.npz"
            branches.pi.publish(dest,**bundle)
        stats.append(dict(seed=seed,world=world,days=len(ds),paths=len(rr),plans=len(records),
                          natural_plans=len(np.unique(natural)),counterfactuals=len(bundle["x"])))
        print(seed,world,stats[-1],flush=True)
    if not pilot:
        pd.DataFrame(stats).to_csv(study.out/"archive.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/"archive.csv") for s in range(10,15)]).to_csv(HERE/"archive.csv",index=False)
