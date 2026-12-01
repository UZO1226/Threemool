"""Summarize paired windows and episode records from the two official Lee archives."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def horizon(root):
    rows=[]
    for p in (108,148):
        for s in range(10,15):
            data=pd.read_csv(root/f"h{p}_{s}.csv.gz")
            assert not data.duplicated(["day","step"]).any()
            y={}
            for h in (4,12):
                lo=data[[f"low_{h}_{m}" for m in range(5)]].to_numpy()
                hi=data[[f"high_{h}_{m}" for m in range(5)]].to_numpy()
                y[h]=((lo>0)&(hi==0)).any(axis=1)
            gained=(~y[4]&y[12]).sum()
            lost=(y[4]&~y[12]).sum()
            assert y[4].sum()+gained-lost==y[12].sum()
            rows.append(dict(prefix=p,seed=s,n=len(data),y1=y[4].sum(),y3=y[12].sum(),
                             gained=gained,lost=lost,passes=y[4].any() and y[12].sum()>=2*y[4].sum()))
    return pd.DataFrame(rows)


def episodes(root):
    rows=[]
    for seed in range(10):
        if seed<5:
            directory=root/"sources/e63/e63_study/comparisons"/f"seed_{seed}"
            names=["baseline_native","candidate_matched"]
        else:
            directory=root/"sources/e68/results/e68_fresh_references"/f"seed_{seed}"
            names=["original_fcsrl_native","e63_matched"]
        tables=[]
        for name in names:
            obj=json.loads((directory/(name+".json")).read_text())
            tab=pd.DataFrame(obj["rows"]).set_index(["day","member","noise_draw"]).sort_index()
            assert len(tab)==1600 and tab.index.is_unique
            tables.append(tab)
        a,b=tables
        assert a.index.equals(b.index)
        nh=np.rint((b.nh4_viol_pct-a.nh4_viol_pct)*.95).astype(int)
        do=np.rint((b.do_viol_pct-a.do_viol_pct)*.95).astype(int)
        delta=(b.air_m3-a.air_m3).mean()
        assert abs(delta/a.air_m3.mean())<=.01
        rows.append(dict(seed=seed,n=len(nh),delta_air_m3=delta,delta_nh_steps=nh.mean(),
                         delta_do_steps=do.mean(),do_lower=(do<0).sum(),nh_higher=(nh>0).sum(),
                         both=((do<0)&(nh>0)).sum(),
                         nh_net_when_do_lower=int(nh[do<0].sum()),
                         nh_net_other=int(nh[do>=0].sum())))
    return pd.DataFrame(rows)


def replay_errors(root):
    rows=[]
    for seed in range(10):
        check=json.loads((root/f"replay_check_{seed}.json").read_text())
        for name,errors in zip(("actor","selector"),check["errors"]):
            air,nh,do=errors
            rows.append(dict(seed=seed,policy=name,max_air_m3=air,max_nh_steps=nh,
                             max_do_steps=do,seed_validated=check["valid"]))
    return pd.DataFrame(rows)


def states(root):
    rows=[]
    for s in range(10):
        checks=root/f"replay_check_{s}.json"
        if not checks.exists() or not json.loads(checks.read_text())["valid"]:
            continue
        arr=np.load(root/f"lee_{s}.npz")["steps"]
        for g,name in enumerate(("nh_above","do_above_only","other")):
            for sign in (-1,0,1):
                sel=(arr[:,:,0]==g)&(arr[:,:,1]==sign)
                nh=(arr[:,:,5]-arr[:,:,4])[sel].sum()
                do=(arr[:,:,7]-arr[:,:,6])[sel].sum()
                rows.append(dict(seed=s,state=name,direction=sign,decisions=sel.sum(),
                                 delta_nh_steps=int(nh),delta_do_steps=int(do)))
    return pd.DataFrame(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    for name,f in [("horizons",horizon),("episodes",episodes),("replay_errors",replay_errors),("state_direction",states)]:
        t=f(a.root)
        if not t.empty:
            t.to_csv(a.out/(name+".csv"),index=False)
            print(name,t.to_string(index=False))
