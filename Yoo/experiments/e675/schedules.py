"""Preserve date, controller and counts while permuting the five member assignments."""
from argparse import ArgumentParser
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e673"))
from week_mix import load,policy,ENDS,FIELDS

ORDER = np.array(list(permutations(range(5))))
MODES = ("sensor","sensor_vote","pooled")
N = 16384


def dataset(root,pilot):
    b,_,menu = load(root)
    saved = pd.read_csv(HERE.parent/"e674/decisions.csv").set_index(policy.KEY+policy.ID+["mode"])
    ref = pd.read_csv(HERE.parent/"e674/metrics.csv").set_index(policy.KEY+["mode","control","end"])
    seeds = [11] if pilot else list(range(10,15))
    periods = {}
    for stage in ("fit","check"):
        days = sorted(b.frame.query("stage==@stage").day.unique())
        # date, permutation, policy, seed, world, endpoint, physical metric
        values = np.zeros((len(days),120,3,len(seeds),2,2,4))
        neutral = np.zeros((len(days),len(seeds),2,2))
        for s,seed in enumerate(seeds):
            for w,world in enumerate(("raw","refit")):
                key = seed,stage,world
                rows = b.frame.groupby(policy.KEY).indices[key]
                for d,date in enumerate(days):
                    r = rows[b.frame.day.to_numpy()[rows]==date]
                    r = r[np.argsort(b.frame.member.to_numpy()[r])]
                    np.testing.assert_array_equal(b.frame.member.to_numpy()[r],np.arange(5))
                    assert b.frame.active.iloc[r].nunique()==1
                    ix = pd.MultiIndex.from_frame(b.frame.iloc[r][policy.KEY+policy.ID])
                    neutral[d,s,w] = b.base[r,:,0].mean(axis=0)
                    for m,mode in enumerate(MODES):
                        expert = saved.xs(mode,level="mode").loc[ix,"expert"].to_numpy()
                        arm = menu[r[None,:],expert[ORDER]]
                        values[d,:,m,s,w] = b.delta[r[None,:],arm].mean(axis=1)
                for control,phys in (("policy",values[:,0,:,s,w].mean(axis=0)),
                                     ("matched",values[:,:,:,s,w].mean(axis=(0,1)))):
                    for m,mode in enumerate(MODES):
                        for j,end in enumerate(ENDS):
                            rec = ref.loc[*key,mode,control,end]
                            saving = -100*phys[m,j,0]/neutral[:,s,w,j].mean()
                            np.testing.assert_allclose(rec[FIELDS+["saving"]].to_numpy(float),
                                                       np.r_[phys[m,j],saving],atol=1e-7,rtol=0)
        periods[stage] = days,values,neutral
    return periods


def passed(delta,neutral):
    limit = np.array(policy.LIMIT)
    costs = delta.copy()
    costs[...,0] *= 100/neutral
    return (costs<=limit+1e-9).all(axis=(-1,-2,-3))


def run(root,pilot):
    bank = dataset(root,pilot)
    rng = np.random.default_rng(675)
    draws = 128 if pilot else N
    schedules,omissions = {},[]
    for stage,(dates,val,neutral) in bank.items():
        count = len(dates)
        choices = rng.integers(120,size=(draws,count))
        independent = []
        for chunk in np.array_split(choices,max(1,draws//128)):
            means = val[np.arange(count)[None,:],chunk].mean(axis=1)
            independent.append(passed(means,neutral.mean(axis=0)))
        fixed = passed(val.mean(axis=0),neutral.mean(axis=0))
        schedules[stage] = {"fixed":fixed,"independent":np.concatenate(independent)}
        for j,d in enumerate(dates):
            keep = np.arange(count)!=j
            success = passed(val[keep,0].mean(axis=0),neutral[keep].mean(axis=0)).sum(axis=-1)
            for mode,n in zip(MODES,success):
                omissions.append(dict(stage=stage,excluded=d,mode=mode,passed=n))
    tails,freq = [],[]
    for kind in ("fixed","independent"):
        f,c = schedules["fit"][kind],schedules["check"][kind]
        for period,arr in (("fit",f),("check",c),("both",f&c)):
            observed = {"fit":schedules["fit"]["fixed"][0],"check":schedules["check"]["fixed"][0],
                        "both":schedules["fit"]["fixed"][0]&schedules["check"]["fixed"][0]}[period].sum(axis=-1)
            counts = arr.sum(axis=-1)
            for mode,values,actual in zip((*MODES,"best_of_three"),(*counts.T,counts.max(axis=1)),(*observed,observed.max())):
                n = int((values>=actual).sum())
                tails.append(dict(kind=kind,stage=period,mode=mode,actual=actual,draws=len(values),
                                  extreme=n,fraction=n/len(values),adjusted=(n+1)/(len(values)+1) if kind=="independent" else n/len(values)))
                for k in range(arr.shape[-1]+1):
                    freq.append(dict(kind=kind,stage=period,mode=mode,passed=k,count=(values==k).sum()))
    table = pd.DataFrame(tails)
    print(table.query("stage=='check' and mode in ('sensor','best_of_three')").to_string(index=False),flush=True)
    if not pilot:
        for name,obj in (("tails",table),("distribution",pd.DataFrame(freq)),("omit_day",pd.DataFrame(omissions))):
            obj.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.root,args.pilot)
