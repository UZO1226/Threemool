"""Combine the measured process response with the currently executable corrective flow."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e399"))
import controller
from controller import capacity, mag, pi

PROJECT = "e403_next_authority"
MENUS = ("immediate", "free_when_zero", "all")
assert mag.MENU == ("cut","off","both")


def options(sign,menu):
    """Map a proposed table entry to a menu index allowed at the observed sign."""
    n = len(sign)
    ids = np.tile(np.arange(3),(n,1))
    if menu != "all":
        ids[sign<0,2] = 0
        ids[sign>0,1] = 0
        if menu=="immediate":
            ids[sign==0] = 0
    return ids


def measured_callback(codes):
    start = np.where(codes,6*((codes-1)//3)+12,120)
    change = np.zeros(len(codes))
    visits = np.zeros(len(codes),int)
    def record(t,obs,log,base,goal,candidate,accepted):
        now = (t==start+1)&(codes>0)
        change[now] = np.where(accepted[now],candidate[now]-base[now],0.)
        visits[now] += 1
        return (t>=start)&(t<start+6)&(candidate<base)
    return record,change,visits


def live(root,seed):
    study = pi.HistoricalStudy(seed,root/PROJECT)
    for stage,world in product(("fit","check"),pi.WORLDS):
        day,member,codes,arms = mag.observed.directions.load(root,seed,stage,world)
        callback,delta,visits = measured_callback(codes)
        trace,_ = pi.simulate(study,world,study.dates[stage],codes,"both",initial_pulse=False,recovery_switch=callback)
        np.testing.assert_array_equal(trace,arms["cut"])
        np.testing.assert_array_equal(visits,codes>0)
        rows = np.flatnonzero(codes)
        t = 6*((codes[rows]-1)//3)+13
        with np.load(root/"e392_single_step_probe"/f"s{seed}"/stage/world/"cut.npz") as f:
            paths = f["paths"]
            expected = paths[3,rows,t,0]-paths[0,rows,t,0]
            np.testing.assert_array_equal(delta[rows],expected)
            np.testing.assert_array_equal(paths[1,rows,t,0]-paths[0,rows,t,0],np.minimum(expected,0.))
        pi.publish(study.out/(stage+"_"+world+".npz"),day=day,member=member,code=codes,delta=delta)
    print(seed,"verified",flush=True)


def bounds(root):
    old = pd.read_csv(mag.HERE/"bounds.csv").query("scheme=='magnitude' and scope=='common'").set_index("seed")
    scores,rules,metrics,activity = [],[],[],[]
    for seed in range(10,15):
        edges,_ = mag.boundaries(root,seed)
        cases = []
        for stage,world in product(("fit","check"),pi.WORLDS):
            on,labels,cost,paths,neutral = mag.read(root,seed,stage,world,edges)
            with np.load(root/PROJECT/f"s{seed}"/(stage+"_"+world+".npz")) as f:
                np.testing.assert_array_equal(on,f["code"]>0)
                sign = np.sign(f["delta"]).astype(int)
            z = labels["magnitude"]+50*(sign+1)
            cases.append((stage,world,on,z,sign,cost,paths,neutral))
            for s in (-1,0,1):
                activity.append(dict(seed=seed,stage=stage,world=world,sign=s,routes=int((on&(sign==s)).sum())))
        keys = np.unique(np.concatenate([z[on] for _,_,on,z,*_ in cases]))
        prev = -np.inf
        for menu in MENUS:
            groups = []
            for _,_,on,z,sign,cost,_,_ in cases:
                movable = cost[np.arange(len(on))[:,None],options(sign,menu)]
                groups.append(np.stack([movable[on&(z==k)].sum(0) for k in keys]))
            _,opt,pick = capacity.optimize(np.concatenate(groups,axis=2))
            val = -np.inf if opt is None else opt
            assert val>=prev-1e-7
            prev = val
            key=dict(seed=seed,menu=menu)
            scores.append(dict(**key,worst_pct=opt,half=val>=.5-1e-8))
            if pick is None:
                continue
            mapping = np.zeros(150,int)
            mapping[keys] = pick
            rules.extend(dict(**key,state=k,choice=mag.MENU[a]) for k,a in zip(keys,options(keys//50-1,menu)[np.arange(len(keys)),pick]))
            physical_scores = []
            for stage,world,on,z,sign,_,paths,neutral in cases:
                a = options(sign,menu)[np.arange(len(on)),mapping[z]]
                chosen = np.where(on,mag.IDS[a],0)
                trace = paths[chosen,np.arange(len(on))]
                for end in capacity.ENDS:
                    base = capacity.report.physical(neutral,end).mean(0)
                    diff = capacity.report.physical(trace,end).mean(0)-base
                    pct = -100*diff[0]/base[0]
                    assert np.all(diff[1:]<=capacity.LIMIT[1:]+1e-8)
                    physical_scores.append(pct)
                    metrics.append(dict(**key,stage=stage,world=world,end=end,saving_pct=pct,
                                        **dict(zip(capacity.report.MEASURES,diff))))
            np.testing.assert_allclose(opt,min(physical_scores),atol=1e-7,rtol=0)
        assert prev>=old.loc[seed,"worst_pct"]-1e-7
    for n,rows in (("bounds",scores),("rules",rules),("metrics",metrics),("activity",activity)):
        pd.DataFrame(rows).to_csv(HERE/(n+".csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    args=p.parse_args()
    if args.seed is None:
        bounds(args.root)
    else:
        live(args.root,args.seed)
