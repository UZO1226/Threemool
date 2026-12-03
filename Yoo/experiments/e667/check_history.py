"""Independently replay split inputs, sequential decisions and physical outcomes."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from episode_history import HERE, CUTOFF, FIELDS, ENDS, MODES, reached, policy
from all_prefixes import sources,PROJECT


def sensor(path,t):
    air,nh,do = path[t-1]
    last = path[t-2]
    return np.r_[np.round(air*.25),np.round([nh,do,nh-last[1],do-last[2]],2)]


def physical(trace,end):
    air,nh,do = np.moveaxis(trace[...,:end,:],-1,0)
    return np.stack((air.sum(axis=-1)/4,(nh>4).sum(axis=-1)*15,(do>2).sum(axis=-1)*15,
                     nh.mean(axis=-1)),axis=-1)


def verify(root):
    cuts = pd.read_csv(HERE/"rules.csv",dtype={"early":str}).set_index(["mode","cutoff"])
    bounds = pd.read_csv(HERE/"bounds.csv",dtype={"early":str}).set_index(["mode","period"])
    logs = pd.read_csv(HERE/"decisions.csv").groupby(policy.KEY+["mode"])
    results = pd.read_csv(HERE/"metrics.csv").set_index(policy.KEY+["mode","control","end"])
    centers = pd.read_csv(HERE.parent/"e656/centers.csv").query("method=='expanded'").groupby(["cutoff","minute"])
    centers = {k:(np.stack([np.fromstring(s,sep="|") for s in g.sort_values("state").center]),
                  np.fromstring(g.scale.iloc[0],sep="|")) for k,g in centers}
    flags_seen,expected_bounds = [],[]
    inputs = reached.logs()
    for key in inputs[0].groups:
        days,members,code,current,off,release,_ = sources(root,key,inputs)
        with np.load(root/PROJECT/f"s{key[0]}"/f"{key[1]}_{key[2]}.npz") as archive:
            paths = np.stack([release,archive["traces"]],axis=1).reshape(12,*off.shape)
        idx = pd.MultiIndex.from_arrays([days,members],names=policy.ID)
        for mode in MODES:
            g = logs.get_group((*key,mode)).set_index(policy.ID).loc[idx].reset_index()
            controls = {"policy":[], key[1]:[], "both":[]}
            for i,row in enumerate(g.itertuples()):
                t = 15+6*((code[i]-1)//3) if code[i] else 2
                nh,do = release[0,i,:t,1:].T
                history = sum(nh>4)>sum(do>2)
                recent = nh[-1]>4 and do[-1]<=2
                assert history==row.history and recent==row.recent and row.slot==t and row.active==bool(code[i])
                for scope in controls:
                    date = row.cutoff if scope=="policy" else CUTOFF
                    expected_date = str(pd.Timestamp(str(days[i])).to_period("W-SUN").start_time.date()) if key[1]=="fit" else CUTOFF
                    assert row.cutoff==expected_date
                    model = cuts.loc[mode,date] if scope=="policy" else bounds.loc[mode,scope]
                    ready = (date,45) in centers and (date,60) in centers and cuts.loc[mode,date].train_days>=2
                    def nearest(p,minute):
                        if not ready:
                            return 0
                        c,scale = centers[date,minute]
                        return int((((sensor(p,t+int(minute==60))-c)/scale)**2).sum(axis=1).argmin())
                    state = nearest(release[0,i],45)
                    flag = {"history":history,"recent":recent,"base":False,"clock":t>cuts.loc[mode,date].clock}[mode]
                    if scope=="policy" and mode=="base" and key[1]=="fit" and code[i]:
                        flags_seen.append((days[i],t,history,recent,sensor(release[0,i],t)))
                    if model.split==state and flag:
                        state=4
                    parent = int(model.early[state])
                    mid = nearest(release[2*parent,i],60)
                    branch = 2*parent+((int(model.second)>>(3-mid))&1)
                    latest = release[branch,i,t+1]
                    final = 2*int(latest[1]>3.2)+int(latest[2]>2)
                    arm = 2*branch+((int(model["last"])>>(3-final))&1)
                    if scope=="policy":
                        assert (row.state,row.branch,row.arm)==(state,branch,arm)
                    controls[scope].append(arm)
            for end in ENDS:
                costs = physical(paths,end)
                zero = physical(off,end).mean(axis=0)
                rr = np.arange(len(days))
                av = {k:costs[v,rr].mean(axis=0) for k,v in controls.items()}
                random = np.zeros(4)
                for positions in g.groupby(["day","branch"]).indices.values():
                    for arm in g.iloc[positions].arm:
                        random += costs[arm,positions].mean(axis=0)
                av["matched"] = random/len(days)
                for method,means in av.items():
                    delta = means-zero
                    saved = -100*delta[0]/zero[0]
                    ok = saved>=.5-1e-9 and (delta[1:]<=policy.LIMIT[1:]+1e-9).all()
                    if method in ("matched","policy"):
                        row = results.loc[(*key,mode,method,end)]
                        np.testing.assert_allclose(row[FIELDS+["saving"]].to_numpy(float),np.r_[delta,saved],atol=1e-8,rtol=0)
                        assert ok==row.half
                    else:
                        expected_bounds.append(dict(mode=mode,scope=method,seed=key[0],ok=ok))
    seen = pd.DataFrame(flags_seen,columns=["day","slot","history","recent","obs"])
    all_dates = pd.read_csv(HERE/"decisions.csv").query("stage=='fit'").day.unique().astype("datetime64[D]")
    for (mode,date),row in cuts.iterrows():
        donors = seen[(pd.to_datetime(seen.day)+pd.Timedelta(days=1))<pd.Timestamp(date)]
        assert row.train_days==sum(all_dates+1<np.datetime64(date))
        assert row.clock==(donors.slot.median() if len(donors) else -1.)
        if row.split>=0:
            c,scale = centers[date,45]
            state = (((np.stack(donors.obs)[:,None]-c)/scale)**2).sum(axis=2).argmin(axis=1)
            flag = donors.slot>row.clock if mode=="clock" else donors[mode]
            for side in (flag,~flag):
                assert donors.loc[(state==row.split)&side,"day"].nunique()>=2
    truth = pd.DataFrame(expected_bounds).groupby(["mode","scope","seed"]).ok.all().groupby(["mode","scope"]).sum()
    for key,k in truth.items():
        assert int(bounds.loc[key,"common"])==k
    print(f"Verified {len(results)} physical endpoints, {len(logs.obj)} decisions, all selected split supports and oracle witnesses.")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
