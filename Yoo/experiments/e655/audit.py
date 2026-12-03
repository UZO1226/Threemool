"""Recount both ballots and compute endpoint costs in replayed physical units."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from vote import HERE, fb, policy, tally


def recount(votes):
    parents = Counter(a//2 for a in votes)
    parent = min(parents,key=lambda p:(-parents[p],p))
    second = Counter(a%2 for a in votes if a//2==parent and parent!=3)
    return (6 if parent==3 else 2*parent+int(second[1]>second[0]),
            parents[parent],second[0],second[1])


def run(root):
    for votes in ([6,0,1,6],[0,1,3,6],[4,5,3,3,4],[6,6,1]):
        a,c,l,h = tally(np.array(votes)[:,None])
        assert recount(votes)==(a[0],c[0].max(),l[0],h[0])
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    feedback = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    logs = pd.read_csv(HERE/"decisions.csv",dtype={"ballots":str})
    dates = pd.to_datetime(logs.loc[logs.stage.eq("fit"),"day"].unique())
    for r in pd.read_csv(HERE/"rules.csv").itertuples():
        mature = dates[dates+pd.Timedelta(days=1)<pd.Timestamp(r.cutoff)]
        assert pd.Timestamp(r.omit) in mature and len(mature)==r.days+1
    output = pd.read_csv(HERE/"metrics.csv").set_index(policy.KEY+["method","control","end"])
    original = pd.read_csv(HERE.parent/"e653/metrics.csv").query("width==4").set_index(policy.KEY+["method","end"])
    grouped = logs.groupby(policy.KEY+["method"])
    for key in calendar.groups:
        day,member,paths,neutral,_,_ = fb.prev.options.cell(root,key,calendar,feedback)
        _,_,code,_,_,_ = policy.plant.load(root,key,calendar)
        ids = pd.MultiIndex.from_arrays([day,member],names=policy.ID)
        for mode in ("single","outcomes","both"):
            g = grouped.get_group((*key,mode)).set_index(policy.ID).loc[ids].reset_index()
            shuffle = {}
            for i,r in enumerate(g.itertuples()):
                votes = [int(s) for s in r.ballots]
                assert len(votes)==r.folds and recount(votes)==(r.arm,r.max_first,r.low60,r.high60)
                t = 15+6*((code[i]-1)//3) if code[i] else 2
                possible = tuple(paths[1:6:2,i,t+1,0]>paths[:6:2,i,t+1,0])
                shuffle.setdefault((r.day,r.category,possible),[]).append(i)
                novel = bool(r.arm==6 and np.all(np.any(paths[:6,i,:,0]!=paths[9,i,:,0],axis=1)))
                assert r.novel==novel
            arms = np.array(fb.prev.MENU)[g.arm]
            for end in policy.first.ENDS:
                def physical(trace):
                    a,n,d = np.moveaxis(trace[...,:end,:],-1,0)
                    return np.stack((a.sum(axis=-1)/4,15*(n>4).sum(axis=-1),15*(d>2).sum(axis=-1),n.mean(axis=-1)),axis=-1)
                base = physical(neutral).mean(axis=0)
                costs = physical(paths)
                direct = costs[arms,np.arange(len(day))].sum(axis=0)
                shuffled = np.zeros(4)
                for group in shuffle.values():
                    for source in group:
                        shuffled += costs[arms[source],group].mean(axis=0)
                for control,val in (("policy",direct),("matched",shuffled)):
                    delta = val/len(day)-base
                    saving = -100*delta[0]/base[0]
                    fields = policy.first.FIELDS+["saving"]
                    rec = output.loc[(*key,mode,control,end)]
                    np.testing.assert_allclose(rec[fields].to_numpy(float),np.r_[delta,saving],atol=1e-8)
                    assert rec.half==bool(saving>=.5-1e-9 and (delta[1:]<=policy.LIMIT[1:]+1e-9).all())
                    if mode=="single":
                        label = "sensor" if control=="policy" else "matched"
                        np.testing.assert_allclose(original.loc[(*key,label,end),fields].to_numpy(float),np.r_[delta,saving],atol=1e-8)
    print(f"Verified {len(logs)} two-stage votes and {len(output)} physical endpoint records.")


if __name__=="__main__":
    run(Path(sys.argv[1]))
