"""Test a date-independent lookup table and one split per observed operating state."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e596 import partition as part
from e597 import compact

PROJECT = "e597_reusable_tail"
GROUPS = {"plan":["parent"],"delivery":["delivery"],"joint":["parent","delivery"]}


def delivery(gap,high):
    # Positive alternatives are accepted at high, negative alternatives at low.
    return np.select([gap>0,gap<0],[1+high,3+(1-high)],default=0).astype(int)


def data(root,seed,stage):
    frame,cases = part.load(root,seed,stage)
    tags = []
    for world,case in zip(part.late.tree.dose.pi.WORLDS,cases):
        day,_,routes,paths,_ = case
        rr = np.arange(len(day))
        with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
            act,code = f["actions"][0],f["code"]
        t = np.where(code,14+6*((code-1)//3),0)
        first = paths[routes[0],rr,t,0]
        active = code>0
        high = (first==act[:,1]).astype(int)
        gap = part.late.flow_gap(act)
        tags.extend(delivery(gap,high))
        assert ((first[active]==act[active,0])|(first[active]==act[active,1])).all()
        np.testing.assert_array_equal(delivery(gap,high)[active]%2==0,
            ((first!=act[:,4])|(gap==0))[active])
    return frame.assign(delivery=tags,stage=stage),cases


def effects(cases,horizon):
    parts = [part.late.early.evening.effects(c,horizon) for c in cases]
    return np.concatenate([np.concatenate((parts[0],np.zeros_like(parts[0])),axis=2),
                           np.concatenate((np.zeros_like(parts[1]),parts[1]),axis=2)])


def run(root,seed,pilot):
    stages = ("fit","check")
    tables = [data(root,seed,stage) for stage in stages]
    frame = pd.concat([t[0] for t in tables],ignore_index=True)
    bounds,metrics,schedules = [],[],[]
    solved = {}
    for horizon in ("original","long"):
        a,b = [effects(c,horizon) for _,c in tables]
        cost = np.concatenate((np.concatenate((a,np.zeros_like(a)),axis=2),
                               np.concatenate((np.zeros_like(b),b),axis=2)))
        for name,cols in GROUPS.items():
            for scope in ("constant","free"):
                key = dict(seed=seed,horizon=horizon,group=name,scope=scope)
                simpler = [(name,"constant")] if scope=="free" else []
                if name=="joint":
                    simpler.extend((g,scope) for g in ("plan","delivery"))
                rules = next((solved[horizon,g,s] for g,s in simpler if solved.get((horizon,g,s)) is not None),None)
                impossible = horizon=="long" and solved["original",name,scope] is None
                if rules is None and not impossible:
                    if scope=="free":
                        rules = compact.solve(frame,cost,cols,scope,shortlist=True)
                    if rules is None:
                        rules = compact.solve(frame,cost,cols,scope)
                solved[horizon,name,scope] = rules
                print(seed,horizon,name,scope,rules is not None,flush=True)
                bounds.append(dict(**key,feasible=rules is not None,groups=frame.dropna(subset=["program"]).groupby(cols).ngroups))
                if rules is None:
                    continue
                for stage,(f,c) in zip(stages,tables):
                    physical,chosen = part.audit(f,c,rules[frame.stage==stage],horizon,key|dict(stage=stage))
                    metrics.extend(physical)
                    schedules.append(chosen.assign(parent=f.parent.to_numpy(),delivery=f.delivery.to_numpy()))
        if pilot:
            return
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(bounds).to_csv(dest/"bounds.csv",index=False)
    pd.DataFrame(metrics,columns=["seed","horizon","group","scope","stage","world","end","saving","air","nh","do","mean_nh"]).to_csv(dest/"metrics.csv",index=False)
    columns = ["world","day","member","col","threshold","left","right","tail","seed","horizon","group","scope","stage","parent","delivery"]
    records = pd.concat(schedules) if schedules else pd.DataFrame(columns=columns)
    records.to_csv(dest/"choices.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("bounds","metrics","choices"):
            pd.concat([part.read(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)]).to_csv(HERE/f"{name}.csv",index=False)
