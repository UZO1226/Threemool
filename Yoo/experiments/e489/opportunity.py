"""Certify how much choice remains after the first late guarded reduction."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e341"))
import capacity
sys.path.insert(0,str(HERE.parent/"e472"))
import information

PROJECT="e489_late_choice_opportunities"
ARMS=("high_one","high_four","original","ready_four")


def read(root,seed,stage,world):
    folder=f"s{seed}"
    with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
        day,member=f["day"],f["member"]
        neutral=np.stack([f[k] for k in ("air","nh4","max_do")],axis=-1)
    traces,events=[],[]
    for name in ARMS:
        with np.load(root/"e488_late_air_feedback"/folder/f"{stage}_{world}_{name}.npz") as f:
            np.testing.assert_array_equal(day,f["day"])
            np.testing.assert_array_equal(member,f["member"])
            traces.append(f["trace"])
            events.append(f["selected"])
    for i in range(len(day)):
        four=np.flatnonzero(events[1][i])
        np.testing.assert_array_equal(np.flatnonzero(events[0][i]),four[:1])
        end=four[1] if len(four)>1 else 120
        np.testing.assert_array_equal(traces[0][i,:end],traces[1][i,:end])
    paths=np.stack(traces)
    return day,member,paths,neutral,capacity.contributions(paths,neutral)


def run(root,seed,pilot):
    bounds,witness,metrics=[],[],[]
    tables=(bounds,witness,metrics,[])
    for stage in (("fit",) if pilot else ("fit","check")):
        data={w:read(root,seed,stage,w) for w in ("raw","refit")}
        for size in (2,3,4):
            arms=ARMS[:size]
            cells={w:(day,mem,p[:size],neutral,d[:,:size]) for w,(day,mem,p,neutral,d) in data.items()}
            day=next(iter(cells.values()))[0]
            for mode,worlds in (("calendar",cells),("paired_member",cells),("free",{"raw":cells["raw"]}),
                                ("free",{"refit":cells["refit"]})):
                key=dict(seed=seed,stage=stage,arms=size)
                capacity.evaluate(worlds,mode,key,tables)
                groups=day if mode=="calendar" else np.arange(len(day))
                group_cost=np.stack([np.concatenate([c[-1][groups==g].sum(0) for c in worlds.values()],axis=1)
                                     for g in np.unique(groups)])
                expected=information.feasible(group_cost,False)
                assert bounds[-1]["half"]==(expected is not None)
        print(seed,stage,"all late-choice capacities checked",flush=True)
    b=pd.DataFrame(bounds)
    for _,g in b.groupby(["stage","mode","worlds"]):
        v=g.sort_values("arms").exact.fillna(-np.inf).to_numpy()
        assert (v[1:]+1e-7>=v[:-1]).all()
    if pilot:
        return
    dest=root/PROJECT/f"s{seed}"
    dest.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(witness,columns=["seed","stage","arms","mode","world","day","member","action"]).to_csv(dest/"witness.csv",index=False)
    pd.DataFrame(metrics,columns=["seed","stage","arms","mode","world","end","saving_pct",*capacity.report.MEASURES]).to_csv(dest/"metrics.csv",index=False)
    b.to_csv(dest/"bounds.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("bounds","metrics","witness"):
            d=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="bounds":
                d.groupby(["seed","arms","mode","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
