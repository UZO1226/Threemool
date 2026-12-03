"""Choose one weekly, causal sensor table using joint physical limits on the same seeds."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e687"))
from sensor_tables import (KEY,LIMIT,SCALE,SIZE,aggregate,augment,branches,native,
                           neutral_days,prior,read,replay,score,verify_endpoints)

MODES = ("four","five","quality","native_four")


def select(outcome,mode,brute=False):
    costs = outcome.reshape(len(outcome),5,2,2,4)
    gap = (costs-LIMIT)/SCALE
    full = np.maximum(0,gap.max(axis=(2,3,4)))
    failure = np.maximum(0,gap[...,1:].max(axis=(2,3,4))) if mode=="quality" else full
    air = costs[...,0].max(axis=(2,3))
    count = 4 if mode in ("four","native_four") else 5
    options = np.arange(len(costs))
    candidates = []
    for group in combinations(range(5),count):
        omitted = next((s+10 for s in range(5) if s not in group),-1)
        worst = failure[:,group].max(axis=1).round(10)
        worst_air = air[:,group].max(axis=1).round(10)
        idx = np.lexsort((options,SIZE[options],worst_air,worst))[0]
        candidates.append((worst[idx],worst_air[idx],SIZE[idx],idx,omitted))
    winner = min(candidates)
    if brute:
        values = []
        for rule,cost in enumerate(costs):
            for group in combinations(range(5),count):
                left = [i+10 for i in set(range(5))-set(group)]
                diff = (cost[list(group)]-LIMIT)/SCALE
                v = diff[...,1:] if mode=="quality" else diff
                values.append((round(max(0.,v.max()),10),round(cost[list(group),:,:,0].max(),10),
                               SIZE[rule],rule,left[0] if left else -1))
        assert winner==min(values)
    return winner,int((full<=1e-9).sum(axis=1).max())


def fixed_capacity(bank,arms,cold):
    records = []
    use = arms.copy()
    use[cold] = 0
    for (seed,stage),rows in bank.frame.groupby(["seed","stage"]).indices.items():
        good = np.ones(len(SIZE),bool)
        air = np.full(len(SIZE),-np.inf)
        for i in bank.frame.iloc[rows].groupby("world").indices.values():
            r = rows[i]
            change = bank.delta[r[:,None],use[r]].mean(axis=0)
            change[...,0] *= 100/bank.base[r,:,0].mean(axis=0)
            good &= (change<=LIMIT+1e-9).all(axis=(1,2))
            air = np.maximum(air,change[...,0].max(axis=1))
        ok = np.flatnonzero(good)
        witness = int(ok[air[ok].argmin()]) if len(ok) else -1
        records.append(dict(seed=seed,stage=stage,passing=len(ok),rule=witness,
                            worst_saving=-air[witness] if len(ok) else np.nan))
    return pd.DataFrame(records)


def run(root,pilot):
    bank,cuts,_ = prior.nearby.load(root)
    x,_ = native(root,bank)
    arms = branches(x)
    extra,base = neutral_days(root)
    cohorts = read(root)
    blocks = {}
    native_costs = {}
    calendar = {}
    for c,cohort in enumerate(cohorts):
        history,z = augment(bank,x,cohort,extra,base)
        expanded = branches(z)
        dates = pd.to_datetime(history.frame.day)
        for cut,rows in bank.frame.groupby(cuts).indices.items():
            if pilot and not bank.frame.iloc[rows].stage.eq("check").any():
                continue
            mature = dates+pd.Timedelta(days=1)<pd.Timestamp(cut)
            past = np.flatnonzero(mature & history.frame.stage.isin(("fit","aux")))
            used = history.frame.iloc[past].query("active").day.nunique()
            if c==0:
                original = np.flatnonzero(mature & history.frame.stage.eq("fit"))
                n = history.frame.iloc[original].query("active").day.nunique()
                calendar[cut] = (rows,used,n)
                if n>=2:
                    native_costs[cut] = aggregate(bank,arms,original)
            if used>=2:
                value = aggregate(history,expanded,past)
                if pilot:
                    # Direct daily contributions, with the reference volume counted once per day.
                    r = past[(history.frame.seed.to_numpy()[past]==11)&(history.frame.world.to_numpy()[past]=="raw")]
                    for rule in (0,124,959):
                        a = [replay(rule,z[i]) for i in r]
                        raw = history.delta[r,a].sum(axis=0)/len(r)
                        raw[:,0] *= 100*len(r)/history.base[r,:,0].sum(axis=0)
                        np.testing.assert_allclose(raw,value[rule,2],atol=1e-9)
                if cut not in blocks:
                    blocks[cut] = np.zeros_like(value)
                blocks[cut] += value/len(cohorts)
    assert len(cohorts)==6
    logs,training = [],[]
    cold = np.zeros(len(arms),bool)
    for cut,(rows,days,native_days) in calendar.items():
        cold[rows] = days<2
        for mode in MODES:
            original = mode=="native_four"
            n = native_days if original else days
            best,omitted,gap,air,maxpass = 0,-1,np.nan,np.nan,0
            if n>=2:
                values = native_costs[cut] if original else blocks[cut]
                (gap,air,_,best,omitted),maxpass = select(values,mode,pilot)
            training.append(dict(mode=mode,cutoff=cut,days=n,rule=best,omitted=omitted,
                                 gap=gap,worst_air=air,max_passing_seeds=maxpass))
            logs.append(bank.frame.iloc[rows][KEY+["active"]].assign(mode=mode,cutoff=cut,row=rows,
                                         rule=best,arm=arms[rows,best]))
    if pilot:
        print(pd.DataFrame(training).to_string(index=False))
        return
    decisions = pd.concat(logs)
    assert decisions.groupby("mode").size().eq(len(bank.frame)).all()
    assert not decisions.duplicated(["mode","row"]).any()
    table,seeds = score(bank,decisions)
    six = verify_endpoints(root,decisions,table)
    cap = fixed_capacity(bank,arms,cold)
    print(seeds.groupby(["mode","control"])[["fit","check","both"]].sum().to_string())
    print(cap.to_string(index=False))
    for name,frame in (("decisions",decisions),("metrics",table),("by_seed",seeds),
                       ("six_conditions",six),("rules",pd.DataFrame(training)),("static_capacity",cap)):
        frame.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.root,args.pilot)
