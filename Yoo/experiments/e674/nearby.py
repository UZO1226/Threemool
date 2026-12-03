"""Choose a weekly expert at 45 minutes from completed paired response histories."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from observable import HERE,policy,load,ENDS,FIELDS,run as check_opportunity


def proportions(menu):
    return np.column_stack([(menu//4==p).mean(axis=1) for p in range(3)])


def features(obs,votes,train):
    raw = np.column_stack((obs,votes))
    scale = raw[train].std(axis=0)
    scale[scale<1e-8] = 1
    return (raw-raw[train].mean(axis=0))/scale


def predict(x,idx,frame,cost,train,mode):
    rank = []
    support = []
    for world in ("raw","refit"):
        pool = train[frame.world.to_numpy()[train]==world]
        per_day = frame.iloc[pool].groupby("day").indices
        dist = ((x[pool]-x[idx])**2).sum(axis=1) if mode!="pooled" else np.zeros(len(pool))
        dates,costs,distances = [],[],[]
        for d,positions in per_day.items():
            nearest = dist[positions].min()
            matched = positions[np.isclose(dist[positions],nearest,atol=1e-10,rtol=0)]
            dates.append(d)
            distances.append(nearest)
            costs.append(cost[pool[matched]].mean(axis=0))
        distances = np.array(distances)
        cutoff = np.sort(distances)[min(5,len(distances))-1]
        keep = distances<=cutoff+1e-10
        rank.append(np.mean(np.array(costs)[keep],axis=0))
        support.append("|".join(np.array(dates)[keep]))
    norm = (np.stack(rank)-policy.LIMIT)/policy.SCALE
    worst = np.maximum(0,norm.max(axis=(0,2,3))).round(10)
    air = norm[...,0].max(axis=(0,2)).round(10)
    choice = np.lexsort((np.arange(24),air,worst))[0]
    return choice,support,worst[choice],air[choice]


def score(b,log,menu):
    records = []
    for key,g in log.groupby(policy.KEY+["mode"]):
        rows,experts = g.row.to_numpy(),g.expert.to_numpy()
        actual = b.delta[rows,g.arm].mean(axis=0)
        random = np.zeros_like(actual)
        for group in g.groupby(["day","active"]).indices.values():
            ids,counts = np.unique(experts[group],return_counts=True)
            r = rows[group]
            for j,n in zip(ids,counts):
                random += b.delta[r,menu[r,j]].mean(axis=0)*n/len(rows)
        for control,d in (("policy",actual),("matched",random)):
            for j,end in enumerate(ENDS):
                saving = -100*d[j,0]/b.base[rows,j,0].mean()
                ok = saving>=.5-1e-9 and (d[j,1:]<=policy.LIMIT[1:]+1e-9).all()
                records.append(dict(zip(policy.KEY+["mode"],key))|dict(end=end,control=control,saving=saving,half=ok)
                               |dict(zip(FIELDS,d[j])))
    return pd.DataFrame(records)


def run(root,pilot):
    b,cuts,eval_menu = load(root)
    dates = pd.to_datetime(b.frame.day)
    logs = []
    with np.load(HERE.parent/"e672/iterations.npz") as archive:
        for cut,idx in b.frame.groupby(cuts).indices.items():
            if pilot and cut!="2021-07-26":
                continue
            if pilot:
                idx = idx[b.frame.seed.to_numpy()[idx]==11]
            past = np.flatnonzero(b.frame.stage.eq("fit") & (dates+pd.Timedelta(days=1)<pd.Timestamp(cut)))
            active = past[b.frame.active.to_numpy()[past]]
            n = b.frame.iloc[active].day.nunique()
            if n>=2:
                ids = archive[cut+"_rows"]
                menu = np.zeros_like(eval_menu)
                menu[ids] = np.concatenate([archive[cut+"_"+m+"_arms"] for m in ("group","pool")]).T
                np.testing.assert_array_equal(menu[idx],eval_menu[idx])
                x = features(b.obs,proportions(menu),active)
                cost = np.zeros((len(menu),24,2,4))
                for world in ("raw","refit"):
                    full = past[b.frame.world.to_numpy()[past]==world]
                    r = full[b.frame.active.to_numpy()[full]]
                    cost[r] = b.delta[r[:,None],menu[r]]
                    cost[r,:,:,0] *= 100/b.base[full,:,0].mean(axis=0)
            for mode in ("sensor_vote","sensor","pooled"):
                cache = {}
                for i in idx:
                    expert,donors,worst,air = 0,["",""],np.nan,np.nan
                    if n>=2 and b.frame.active.iat[i]:
                        signal = x[:,:5] if mode=="sensor" else x
                        signature = tuple(signal[i]) if mode!="pooled" else ()
                        if signature not in cache:
                            cache[signature] = predict(signal,i,b.frame,cost,active,mode)
                        expert,donors,worst,air = cache[signature]
                    logs.append(dict(row=i,cutoff=cut,train_days=n,mode=mode,expert=expert,
                                     arm=eval_menu[i,expert],raw_dates=donors[0],refit_dates=donors[1],
                                     worst=worst,air=air))
    log = pd.DataFrame(logs)
    log = log.join(b.frame[policy.KEY+policy.ID+["active"]],on="row")
    physical = score(b,log,eval_menu)
    seeds = physical.groupby(["mode","control","seed","stage"]).half.all().unstack("stage")
    if not pilot:
        seeds["both"] = seeds.fit & seeds.check
    print(seeds.groupby(["mode","control"]).sum().to_string(),flush=True)
    if not pilot:
        for filename,obj in (("decisions",log.drop(columns="row")),("metrics",physical),("by_seed",seeds.reset_index())):
            obj.to_csv(HERE/f"{filename}.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    if check_opportunity(a.root,a.pilot):
        run(a.root,a.pilot)
        if not a.pilot:
            from check_observable import audit
            audit(a.root)
