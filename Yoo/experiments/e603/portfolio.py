"""Bound joint aeration improvement using the tails offered by nine existing policies."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e599 import support
from e592.verify import match
from e581.verify import integrate

part = support.part
SOURCES = {595: ("keep","after"), 598: ("sensor","pooled"),
           601: ("natural","balanced","balanced_limited"), 602: ("frequency","scarce")}
NAMES = [m for methods in SOURCES.values() for m in methods]
KEYS = ["world","day","member"]
SCOPES = {"global":["global_key"],"plan":["plan_key"],"paired":["stage","day","member"],
          "path":["stage","day","member","world"]}


def policy_bank(root,seed,stage):
    frame,cases = part.load(root,seed,stage)
    frame = frame.assign(stage=stage,global_key=0,plan_key=frame.parent.fillna(-1))
    ix = pd.MultiIndex.from_frame(frame[KEYS])
    active = frame.program.notna().to_numpy()
    offers = []
    for number,methods in SOURCES.items():
        folder = HERE.parent/f"e{number}"
        logs = part.read(folder/"decisions.csv").query("seed==@seed and stage==@stage")
        old = part.read(folder/"metrics.csv").query("seed==@seed and stage==@stage")
        for method in methods:
            if method=="keep":
                tail = np.zeros(len(frame),int)
            else:
                records = logs.query("method==@method").set_index(KEYS).reindex(ix)
                np.testing.assert_array_equal(records["tail"].notna(),active)
                tail = records["tail"].fillna(0).to_numpy(int)
            offers.append(tail)
            for world,case in zip(("raw","refit"),cases):
                day,_,routes,paths,off = case
                rr = np.arange(len(day))
                labels = tail[frame.world==world]
                trace = paths[routes[labels,rr],rr]
                rows = old.query("world==@world and method==@method")
                assert len(rows)==3
                for row in rows.itertuples(index=False):
                    match(integrate(trace,row.end),integrate(off,row.end),pd.Series(row._asdict()))
    return frame,cases,np.column_stack(offers)


def grouped_choice(frame,cost,columns):
    groups = frame.groupby(columns,sort=False).ngroup().to_numpy()
    block = np.zeros((groups.max()+1,*cost.shape[1:]))
    np.add.at(block,groups,cost)
    chosen,_ = support.minimum(block,np.zeros(block.shape[:2],bool),np.ones(len(block),bool))
    return None if chosen is None else chosen[groups]


def run(root,pilot):
    bounds,metrics,decisions,menus = [],[],[],[]
    for seed in range(10,15):
        tables = [policy_bank(root,seed,s) for s in ("fit","check")]
        frame = pd.concat([f for f,_,_ in tables],ignore_index=True)
        offered = np.vstack([o for _,_,o in tables])
        for f,cases,o in tables:
            for world,(day,member,routes,paths,_) in zip(("raw","refit"),cases):
                take = (f.world==world).to_numpy()
                for i in np.flatnonzero(f.loc[take,"program"].notna().to_numpy()):
                    traces = paths[routes[:,i],i,:,0]
                    all_actions = len(np.unique(traces,axis=0))
                    offered_actions = len(np.unique(traces[o[take][i]],axis=0))
                    menus.append(dict(seed=seed,stage=f.stage.iloc[0],world=world,day=day[i],
                                      member=member[i],available=all_actions,offered=offered_actions))
        for horizon in ("original","long"):
            a,b = [support.shared.effects(c,horizon) for _,c,_ in tables]
            cost = np.concatenate([np.concatenate((a,np.zeros_like(a)),axis=2),
                                   np.concatenate((np.zeros_like(b),b),axis=2)])
            selected_cost = cost[np.arange(len(cost))[:,None],offered]
            for scope,columns in SCOPES.items():
                key = dict(seed=seed,horizon=horizon,scope=scope)
                chosen = grouped_choice(frame,selected_cost,columns)
                if scope=="global":
                    available = (selected_cost.sum(axis=0)<=part.LIMIT+1e-9).all(axis=(1,2))
                    assert available.any() == (chosen is not None)
                bounds.append(dict(**key,feasible=chosen is not None))
                if chosen is None:
                    continue
                ids = offered[np.arange(len(frame)),chosen]
                for f,cases,_ in tables:
                    stage=f.stage.iloc[0]
                    mask=frame.stage==stage
                    labels=ids[mask]
                    rules=np.column_stack([-np.ones(len(f)),np.zeros(len(f)),labels,labels])
                    physical,_ = part.audit(f,cases,rules,horizon,key|dict(stage=stage))
                    metrics.extend(physical)
                    decisions.append(f[KEYS].assign(**key,stage=stage,method=np.array(NAMES)[chosen[mask]],tail=labels))
            print(seed,horizon,[b['feasible'] for b in bounds[-4:]],flush=True)
        if pilot:
            return
    for name,data in (("bounds",pd.DataFrame(bounds)),("menus",pd.DataFrame(menus)),
                      ("metrics",pd.DataFrame(metrics)),("choices",pd.concat(decisions))):
        data.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.pilot)
