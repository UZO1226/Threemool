"""Rebuild learned and hindsight actions and costs from observed trajectories."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from history import HERE,cap,fb,policy


def run(root):
    rules = pd.read_csv(HERE/"rules.csv",dtype={"first":str}).set_index("cutoff")
    bounds = pd.read_csv(HERE/"bounds.csv",dtype={"first":str}).set_index("scope")
    logs = pd.read_csv(HERE/"decisions.csv").groupby(policy.KEY)
    dates = pd.to_datetime(logs.obj.query("stage=='fit'").day.unique())
    for date,r in rules.iterrows():
        assert ((dates+pd.Timedelta(days=1))<pd.Timestamp(date)).sum()==r.train_days
    centers = pd.read_csv(HERE.parent/"e656/centers.csv").query("method=='expanded'").groupby(["cutoff","minute"])
    centers = {k:(np.stack([np.fromstring(c,sep="|") for c in g.sort_values("state").center]),
                  np.fromstring(g.scale.iloc[0],sep="|")) for k,g in centers}
    ref = pd.read_csv(HERE/"metrics.csv").set_index(policy.KEY+["mode","end"])
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    feedback = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    witnesses = []
    for key in calendar.groups:
        d,m,paths,off,_,_ = fb.prev.options.cell(root,key,calendar,feedback)
        _,_,code,_,_,_ = policy.plant.load(root,key,calendar)
        ids = pd.MultiIndex.from_arrays((d,m),names=policy.ID)
        g = logs.get_group(key).set_index(policy.ID).loc[ids].reset_index()
        programs = {name:[] for name in ("policy",key[1],"both")}
        groups = {}
        for i,r in enumerate(g.itertuples()):
            t = 15+6*((code[i]-1)//3) if code[i] else 2
            def label(date,minute,path,time):
                if (date,minute) not in centers:
                    return 0
                v,n,o = path[time-1]
                before = path[time-2]
                obs = np.r_[np.round(v/4),np.round([n,o,n-before[1],o-before[2]],2)]
                c,s = centers[date,minute]
                return np.sum(((obs-c)/s)**2,axis=1).argmin()
            for mode in programs:
                date = r.cutoff if mode=="policy" else cap.CUTOFF
                rule = rules.loc[date] if mode=="policy" else bounds.loc[mode]
                p = int(rule["first"][label(date,45,paths[0,i],t)])
                arm = 9
                if p<3:
                    state = label(date,60,paths[2*p,i],t+1)
                    bits = int(rule.late_ids.split("|")[p])
                    arm = 2*p+((bits>>(3-state))&1)
                if mode=="policy":
                    assert r.parent==p and fb.prev.MENU[r.arm]==arm
                    assert r.novel==bool(arm==9 and (paths[:6,i,:,0]!=paths[9,i,:,0]).any(axis=1).all())
                programs[mode].append(arm)
            flags = tuple(paths[1:6:2,i,t+1,0]>paths[:6:2,i,t+1,0])
            groups.setdefault((r.day,r.category,flags),[]).append(i)
        for end in policy.first.ENDS:
            def costs(trace):
                a,n,o = np.moveaxis(trace[...,:end,:],-1,0)
                return np.stack((a.sum(axis=-1)/4,15*(n>4).sum(axis=-1),15*(o>2).sum(axis=-1),n.mean(axis=-1)),axis=-1)
            raw,base = costs(paths),costs(off).mean(axis=0)
            means = {k:raw[v,np.arange(len(d))].mean(axis=0) for k,v in programs.items()}
            shuffled = np.zeros(4)
            for group in groups.values():
                for source in group:
                    shuffled += raw[programs["policy"][source],group].mean(axis=0)
            means["matched"] = shuffled/len(d)
            for mode,mean in means.items():
                diff = mean-base
                savings = -100*diff[0]/base[0]
                ok = bool(savings>=.5-1e-9 and (diff[1:]<=policy.LIMIT[1:]+1e-9).all())
                if mode in ("policy","matched"):
                    rec = ref.loc[(*key,mode,end)]
                    np.testing.assert_allclose(np.r_[diff,savings],rec[policy.first.FIELDS+["saving"]].to_numpy(float),atol=1e-8)
                    assert rec.half==ok
                else:
                    witnesses.append(dict(scope=mode,seed=key[0],ok=ok))
    verified = pd.DataFrame(witnesses).groupby(["scope","seed"]).ok.all().groupby("scope").sum()
    np.testing.assert_array_equal(verified,bounds.loc[verified.index,"common"])
    print(f"Verified {len(logs.obj)} causal choices, {len(ref)} endpoints and three hindsight witnesses.")


if __name__=="__main__":
    run(Path(sys.argv[1]))
