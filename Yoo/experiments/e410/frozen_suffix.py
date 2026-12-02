"""Evaluate the earlier decision with the downstream closed-loop tree kept fixed."""
import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e408"))
import policy as prior

capacity=prior.capacity


def decode(value):
    r=json.loads(value)
    return prior.tree.Tree(tuple(r["actions"]),tuple(r["root"]),tuple(r["child"]),r["side"])


def read(root,seed,stage,world,method,learned):
    d,m,c,neutral,commands=prior.stages.load_choices(root,seed,stage,world)
    active=c>0
    folds=pd.DatetimeIndex(d).to_period("W").astype(str) if stage=="fit" else ["all"]*len(d)
    rules=[decode(learned.loc[(seed,stage,method,f),"rule"]) for f in folds]
    acts,signals,selected=[],[],[]
    for front in ("off","both"):
        paths=commands[front]
        x=prior.signals(paths[0],c)[method]
        picks=np.array([rule.predict(row[None])[0] if on else 0 for rule,row,on in zip(rules,x,active)])
        path=paths[picks,np.arange(len(d))]
        if front=="off":
            with np.load(root/prior.PROJECT/f"s{seed}"/(stage+"_"+world+"_"+method+".npz")) as f:
                for key,expected in (("day",d),("member",m),("code",c),("trace",path),("action",picks)):
                    np.testing.assert_array_equal(f[key],expected)
        acts.append(picks)
        signals.append(x)
        selected.append(path)
    selected=np.stack(selected)
    with np.load(root/prior.model.PROJECT/f"s{seed}"/(stage+"_"+world+".npz")) as f:
        moved=f["delta"]!=0
    sensed=(signals[0]!=signals[1]).any(1)
    changed=acts[0]!=acts[1]
    distinct=(selected[0]!=selected[1]).any(axis=(1,2))
    assert not (sensed & ~moved).any() and not (changed & ~sensed).any()
    np.testing.assert_array_equal(distinct,moved)
    if method=="before":
        assert not sensed.any()
    info=dict(active=active.sum(),moved=moved.sum(),different_inputs=sensed.sum(),
              different_nh_do=(signals[0][:,:2]!=signals[1][:,:2]).any(1).sum(),different_suffix=changed.sum(),
              different_trace=distinct.sum())
    return (d,m,selected,neutral,capacity.contributions(selected,neutral)),info


def run(root):
    learned=pd.read_csv(prior.HERE/"rules.csv").set_index(["seed","stage","method","fold"])
    records,metrics,witness,activity=[],[],[],[]
    for seed,stage,method in product(range(10,15),("fit","check"),prior.METHODS):
        cells={}
        for w in prior.model.pi.WORLDS:
            cells[w],info=read(root,seed,stage,w,method,learned)
            activity.append(dict(seed=seed,stage=stage,world=w,method=method,**info))
        free=[]
        for group,part in (("paired",cells),*((w,{w:c}) for w,c in cells.items())):
            bound,win,met,mins=[],[],[],[]
            key=dict(seed=seed,stage=stage,method=method,group=group)
            capacity.evaluate(part,"paired_member",key,(bound,win,met,mins))
            records.extend(bound)
            metrics.extend(met)
            witness.extend(win)
            if group=="paired":
                paired=bound[0]
            else:
                free.append(bound[0])
        ok=all(r["feasible"] for r in free)
        best=min(r["exact"] for r in free) if ok else None
        if paired["feasible"]:
            assert ok and paired["exact"]<=best+1e-7
        records.append(dict(seed=seed,stage=stage,method=method,group="free",feasible=ok,exact=best,
                            half=ok and best>=.5-1e-8))
    df=pd.DataFrame(records)
    df.groupby(["group","method","seed"]).half.all().to_csv(HERE/"by_seed.csv")
    for row in witness:
        row["first_choice"]=("off","both")[row["action"]]
    for n,data in (("bounds",df),("metrics",metrics),("witness",witness),("activity",activity)):
        pd.DataFrame(data).to_csv(HERE/(n+".csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
