"""Measure how many policy seeds can use one feasible schedule per information group."""
import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e472"))
import information as info

STAGES=("fit","check")
WORLDS=("raw","refit")
SEEDS=tuple(range(10,15))


def row_keys(case,mode):
    day,_,code=case[:3]
    step=14+6*((code-1)//3)
    tags=[]
    for date,t,active in zip(day,step,code>0):
        if not active:
            tags.append(("inactive",0))
        else:
            tags.append(("" if mode=="clock" else str(date),0 if mode=="date" else int(t)))
    return tags


def solve(data,seeds,stages,mode):
    keys={(s,p):row_keys(data[s,p,"raw"],mode) for s in seeds for p in stages}
    names=sorted(set().union(*(set(v) for v in keys.values())))
    lookup={k:i for i,k in enumerate(names)}
    costs=[]
    for s in seeds:
        for stage in stages:
            ids=[lookup[k] for k in keys[s,stage]]
            for w in WORLDS:
                c=data[s,stage,w]
                v=np.zeros((len(names),len(info.MASKS),2,4))
                np.add.at(v,ids,c[4])
                costs.append(v)
    choice=info.feasible(np.concatenate(costs,axis=2),False)
    return None if choice is None else dict(zip(names,choice))


def certify(data,seeds,stage,mode,mapping,records,witness):
    ctx=dict(mode=mode,seeds=",".join(map(str,seeds)),stage=stage)
    for s in seeds:
        for w in WORLDS:
            c=data[s,stage,w]
            tags=row_keys(c,mode)
            ids=np.array([mapping[key] for key in tags])
            trace=c[5][ids,np.arange(len(ids))]
            np.testing.assert_array_equal(trace[c[2]==0],c[5][0,c[2]==0])
            for j,n in enumerate((95,120)):
                water=info.assign.raw.measures(trace[:,:n]).mean(0)
                neutral=info.assign.raw.measures(c[6][:,:n]).mean(0)
                d=water-neutral
                score=np.r_[100*d[0]/neutral[0],d[1:]]
                np.testing.assert_allclose(score,c[4][np.arange(len(ids)),ids,j].sum(0),atol=1e-8,rtol=0)
                assert (score<=info.LIMIT+1e-8).all()
                records.append(dict(**ctx,seed=s,world=w,end=n,saving_pct=-score[0],
                                    air_m3=d[0],nh_min=d[1],do_min=d[2],mean_nh=d[3]))
    for (date,step),idx in mapping.items():
        if date!="inactive":
            witness.append(dict(**ctx,date=date,step=step,mask=info.MASKS[idx]))


def run(root,pilot):
    seeds=SEEDS[:1] if pilot else SEEDS
    data={(s,p,w):info.read(root,s,p,w) for s in seeds for p in STAGES for w in WORLDS}
    old=pd.read_csv(HERE.parent/"e472"/"bounds.csv").query('method=="day"').set_index(["seed","stage"])
    presence=[]
    for stage in STAGES:
        for s in seeds:
            c=data[s,stage,"raw"]
            assert all(np.unique(c[2][c[0]==d]).size==1 for d in np.unique(c[0]))
            for a,b in zip(c[:3],data[s,stage,"refit"][:3]):
                np.testing.assert_array_equal(a,b)
            for w in WORLDS:
                z=data[s,stage,w]
                inactive=z[2]==0
                np.testing.assert_array_equal(z[5][:,inactive],np.broadcast_to(z[5][:1,inactive],z[5][:,inactive].shape))
            assert (solve(data,(s,),(stage,),"date") is not None)==old.loc[(s,stage),"passed"]
            for d,t in sorted(set(row_keys(c,"date_clock"))):
                if d!="inactive":
                    presence.append(dict(stage=stage,seed=s,day=d,step=t))
    actual=pd.DataFrame(presence).sort_values(["seed","stage","day"]).reset_index(drop=True)
    timing=pd.read_csv(HERE.parent/"e478"/"timing.csv")
    expected=timing.loc[timing.seed.isin(seeds),actual.columns].sort_values(["seed","stage","day"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual,expected)
    assert not set(data[seeds[0],"fit","raw"][0])&set(data[seeds[0],"check","raw"][0])
    records,witness,tests=[],[],[]
    maxima={}
    for mode in ("date","date_clock","clock"):
        for size in range(len(seeds),0,-1):
            count=0
            for subset in combinations(seeds,size):
                key=dict(mode=mode,size=size,seeds=",".join(map(str,subset)))
                if not all(old.loc[(s,stage),"passed"] for s in subset for stage in STAGES):
                    tests.append(dict(**key,passed=False,reason="individual_date_bound"))
                    continue
                if mode=="clock":
                    shared=solve(data,subset,STAGES,mode)
                    rule={stage:shared for stage in STAGES}
                else:
                    rule={stage:solve(data,subset,(stage,),mode) for stage in STAGES}
                ok=all(v is not None for v in rule.values())
                tests.append(dict(**key,passed=ok,reason="solved"))
                if ok:
                    count+=1
                    for stage in STAGES:
                        certify(data,subset,stage,mode,rule[stage],records,witness)
            if count:
                break
        maxima[mode]=size if count else 0
        print(mode,maxima[mode],flush=True)
    assert maxima["date_clock"]>=max(maxima["date"],maxima["clock"])
    if not pilot:
        for name,rows in (("bounds",tests),("witness",witness),("metrics",records),("active_times",presence)):
            pd.DataFrame(rows).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    run(a.root,a.pilot)
