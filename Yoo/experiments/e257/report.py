"""Compare the delayed change against the two stored complete trajectories."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

KEYS=("air","nh4","max_do")
ARMS=("delayed","always_900","baseline")


def read(path):
    with np.load(path) as f:
        return {k:f[k] for k in (*KEYS,"day","member","proposed_air")}


def run(source,out):
    records=[]
    episodes=[]
    for p,s,w in product((108,148),range(10,15),("raw","refit")):
        folder=source/w/f"p{p}_s{s}"
        arms=dict(delayed=read(out/w/f"p{p}_s{s}.npz"),
                  baseline=read(folder/"shield_actor_1000.npz"),always_900=read(folder/"shield_actor_900.npz"))
        base=arms["baseline"]
        days=np.unique(base["day"])
        assert len(days)==40
        for name in ARMS:
            log=arms[name]
            np.testing.assert_array_equal(log["day"],base["day"])
            np.testing.assert_array_equal(log["member"],base["member"])
            if name=="delayed":
                for k in (*KEYS,"proposed_air"):
                    np.testing.assert_array_equal(log[k][:,:16],base[k][:,:16])
            for k in KEYS:
                assert log[k].shape==(200,95) and np.isfinite(log[k]).all()
            data=pd.DataFrame(dict(prefix=p,seed=s,model=w,arm=name,day=log["day"],member=log["member"],
                                   air=.25*log["air"].sum(axis=1),nh=(log["nh4"]>4).sum(axis=1)*15,
                                   do=(log["max_do"]>2).sum(axis=1)*15))
            episodes.append(data)
        for comp in ("baseline","always_900"):
            test=np.isin(base["day"],days[20:])
            a,b=arms["delayed"],arms[comp]
            air=.25*(a["air"][test]-b["air"][test]).sum(axis=1).mean()
            nh=15*((a["nh4"][test]>4).astype(int)-(b["nh4"][test]>4)).sum(axis=1).mean()
            do=15*((a["max_do"][test]>2).astype(int)-(b["max_do"][test]>2)).sum(axis=1).mean()
            pct=-100*air/(.25*b["air"][test].sum(axis=1).mean())
            records.append(dict(prefix=p,seed=s,model=w,reference=comp,air=air,nh=nh,do=do,
                                saving_pct=pct,passed=pct>=.5 and nh<=0 and do<=0))
    scores=pd.DataFrame(records)
    scores.to_csv(out/"metrics.csv",index=False)
    pd.concat(episodes).to_csv(out/"episodes.csv",index=False)
    v=scores.groupby(["seed","reference"]).passed.all().unstack()
    v.to_csv(out/"verdict.csv")
    print(v.to_string())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("e201",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.e201,args.out)
