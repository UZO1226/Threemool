"""Replay sensor readouts and report endpoints without using training costs."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from neutral_states import HERE,fb,policy


def run(root):
    rules = pd.read_csv(HERE/"rules.csv",dtype={"early":str,"late":str}).set_index(["method","cutoff"])
    centers = pd.read_csv(HERE/"centers.csv").groupby(["method","cutoff","minute"])
    lookup = {k:(np.stack([np.fromstring(c,sep="|") for c in g.sort_values("state").center]),
                 np.fromstring(g.scale.iloc[0],sep="|")) for k,g in centers}
    logs = pd.read_csv(HERE/"decisions.csv")
    eval_dates = pd.to_datetime(logs.day.unique())
    for (mode,date),r in rules.iterrows():
        used = [] if pd.isna(r.dates) else r.dates.split("|")
        train = set(logs.loc[(logs.stage=="fit") & (pd.to_datetime(logs.day)+pd.Timedelta(days=1)<date),"day"])
        assert train<=set(used) and r.fit_days==len(train) and r.neutral_days==len(set(used))
        assert all(pd.Timestamp(d)+pd.Timedelta(days=1)<pd.Timestamp(date) for d in used)
        for d in set(used)-train:
            assert mode=="expanded" and np.abs((pd.Timestamp(d)-eval_dates).days).min()>1
    logs = logs.groupby(policy.KEY+["method"])
    table = pd.read_csv(HERE/"metrics.csv").set_index(policy.KEY+["method","control","end"])
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    feedback = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    checks = 0
    for key in calendar.groups:
        d,m,paths,off,_,_ = fb.prev.options.cell(root,key,calendar,feedback)
        _,_,code,_,_,_ = policy.plant.load(root,key,calendar)
        idx = pd.MultiIndex.from_arrays((d,m),names=policy.ID)
        for mode in ("same","expanded"):
            g = logs.get_group((*key,mode)).set_index(policy.ID).loc[idx].reset_index()
            groups,arms = {},[]
            for i,row in enumerate(g.itertuples()):
                t = 15+6*((code[i]-1)//3) if code[i] else 2
                rule = rules.loc[(mode,row.cutoff)]
                def state(minute,path,time):
                    slot = mode,row.cutoff,minute
                    if slot not in lookup:
                        return 0
                    v,n,do = path[time-1]
                    old = path[time-2]
                    read = np.r_[np.round(v*.25), np.round([n,do,n-old[1],do-old[2]],2)]
                    c,s = lookup[slot]
                    return np.argmin(np.sum(((read-c)/s)**2,axis=1))
                p = int(rule.early[state(45,paths[0,i],t)])
                a = 9 if p==3 else 2*p+int(rule.late[state(60,paths[2*p,i],t+1)])
                assert a==fb.prev.MENU[row.arm]
                assert row.novel==bool(a==9 and (paths[:6,i,:,0]!=paths[9,i,:,0]).any(axis=1).all())
                arms.append(a)
                flags = tuple(paths[1:6:2,i,t+1,0]>paths[:6:2,i,t+1,0])
                groups.setdefault((row.day,row.category,flags),[]).append(i)
            for end in policy.first.ENDS:
                def physical(trace):
                    a,n,do = np.moveaxis(trace[...,:end,:],-1,0)
                    return np.stack((a.sum(axis=-1)/4,(n>4).sum(axis=-1)*15,
                                     (do>2).sum(axis=-1)*15,n.mean(axis=-1)),axis=-1)
                base = physical(off).mean(axis=0)
                raw = physical(paths)
                direct = raw[arms,np.arange(len(d))].sum(axis=0)
                random = np.zeros(4)
                for group in groups.values():
                    for source in group:
                        random += raw[arms[source],group].mean(axis=0)
                for control,total in (("policy",direct),("matched",random)):
                    diff = total/len(d)-base
                    saving = -100*diff[0]/base[0]
                    rec = table.loc[(*key,mode,control,end)]
                    np.testing.assert_allclose(rec[policy.first.FIELDS+["saving"]].to_numpy(float),np.r_[diff,saving],atol=1e-8)
                    assert bool(rec.half)==bool(saving>=.5-1e-9 and (diff[1:]<=policy.LIMIT[1:]+1e-9).all())
                    checks+=1
    print(f"Verified chronology, both reached sensor decisions and {checks} new endpoint records.")


if __name__=="__main__":
    run(Path(sys.argv[1]))
