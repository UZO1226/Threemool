"""Reconstruct prospective auxiliary schedules and audit the old physical prefixes."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e324"))
import control as calendar
from grid_data import park


def slot(codes):
    return np.where(codes>0,(codes-1)//3,-1)


def policy_codes(plan,readings):
    streamed = calendar.replay([plan]*len(readings),readings)
    result = []
    for d in readings:
        hits = [plan.at(s,np.prod(values)) for s,values in enumerate(d)]
        result.append(next((code for code in hits if code),0))
    np.testing.assert_array_equal(streamed,result)
    return streamed


def plan_for(row):
    grid,fixed,start,high,profile = map(int,row[:5])
    rule = calendar.Rule(fixed,start,bool(high),profile,tuple(row[5:5+len(calendar.GRIDS[grid])]))
    plan = calendar.Plan(grid,rule)
    np.testing.assert_array_equal(plan.encode(),row)
    return plan


def run(root,pilot):
    split,records = park.choices.folds.load_days(root/"e139/main/prefix108/prepared/data.pkl")
    fit,check = np.array(split["train"][:84:7]),np.array(split["train"][84::2])
    tested = np.r_[fit,check].astype("datetime64[D]")
    forbidden = np.unique(tested[:,None]+np.arange(-1,2))
    cutoff = pd.Timestamp(str(check[0])).to_period("W-SUN").start_time.to_datetime64().astype("datetime64[D]")
    logs,authority,native = [],[],[]
    for seed in ([11] if pilot else range(10,15)):
        dates,cost,volume = calendar.join_history(root,seed)
        readings = calendar.inputs(SimpleNamespace(days=records),dates)
        dates = np.array(dates)
        time = dates.astype("datetime64[D]")
        allowed = ~np.isin(time,forbidden)&(time+1<cutoff)
        with np.load(root/"e324_interleaved_starts"/f"s{seed}"/"rules_check.npz") as f:
            old = plan_for(f["interleaved"][0])
            np.testing.assert_array_equal(dates,f["training_days"])
        np.testing.assert_array_equal(calendar.fit(readings,cost,volume)["interleaved"].encode(),old.encode())
        historic = policy_codes(old,readings)
        aux = {}
        for day in dates[allowed]:
            date = np.datetime64(day,"D")
            week = pd.Timestamp(str(day)).to_period("W-SUN").start_time.to_datetime64().astype("datetime64[D]")
            train = allowed & (time+1<week)
            if train.any():
                rule = calendar.fit(readings[train],cost[:,train],volume[:,train])["interleaved"]
                code = policy_codes(rule,readings[dates==day])[0]
            else:
                code = 0
            i = np.flatnonzero(dates==day).item()
            aux[day] = int(code)
            logs.append(dict(seed=seed,day=day,cut=str(week),days=train.sum(),latest=dates[train][-1] if train.any() else "",
                             code=int(code),old=int(historic[i]),same_slot=slot(code)==slot(historic[i])))
        for world in ("raw","refit"):
            seen = set()
            for file in sorted((root/"e422_frozen_flow_branches"/f"s{seed}"/world).glob("batch_*.npz")):
                with np.load(file) as f:
                    ds,ms,code,actions = (f[k] for k in ("day","member","code","actions"))
                expected = historic[pd.Index(dates).get_indexer(ds)]
                np.testing.assert_array_equal(code,expected)
                for i,(day,member) in enumerate(zip(ds,ms)):
                    assert (day,member) not in seen
                    seen.add((day,member))
                    if day not in aux or not aux[day] or slot(aux[day])!=slot(code[i]):
                        continue
                    first = actions[0,i,0]==actions[0,i,1]
                    second = actions[1,i,0]==actions[1,i,1]
                    if first:
                        np.testing.assert_array_equal(actions[1,i,:2],actions[2,i,:2])
                    authority.append(dict(seed=seed,world=world,day=day,member=member,one30=first,one30_45=first and second))
            assert len(seen)==83*5
            with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"fit_{world}.npz") as f:
                a,code,paths = f["actions"],f["code"],f["paths"]
            with np.load(root/"e624_ranked_recovery_branches"/f"s{seed}"/f"fit_{world}.npz") as f:
                stored=f["original"]
            with np.load(root/"e641_guarded_midpoint"/f"s{seed}"/f"fit_{world}.npz") as f:
                mid=f["trace"]
            one = (code>0)&(a[0,:,0]==a[0,:,1])&(a[1,:,0]==a[1,:,1])
            for i in np.flatnonzero(one):
                t = 15+6*((code[i]-1)//3)
                for path in [*paths[:,i],*stored[:,i],mid[i]]:
                    np.testing.assert_array_equal(path[:t+1],paths[0,i,:t+1])
            native.append(dict(seed=seed,world=world,active=sum(code>0),unique_prefix=sum(one)))
        print(seed,len(aux),sum(v>0 for v in aux.values()),"additional dates, active",flush=True)
    if not pilot:
        for name,rows in (("calendar",logs),("cached_prefix",authority),("original_check",native)):
            pd.DataFrame(rows).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.pilot)
