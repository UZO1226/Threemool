"""Rebuild stage observations, nearest centers, date support and raw closed-loop costs."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from cluster_policy import FEATURES, HERE, policy


def run(root):
    keys,ids = policy.KEY,policy.ID
    rules = pd.read_csv(HERE/"rules.csv",dtype={"early":str,"late":str}).set_index(["method","cutoff"])
    centers = pd.read_csv(HERE/"centers.csv").groupby(["method","cutoff","minute"])
    center_map = {}
    for k,tab in centers:
        tab = tab.sort_values("state")
        center_map[k] = (np.stack([np.fromstring(v,sep="|") for v in tab.center]),
                         np.fromstring(tab.scale.iloc[0],sep="|"))
    logs = pd.read_csv(HERE/"decisions.csv").groupby(keys+["method"])
    scores = pd.read_csv(HERE/"metrics.csv").set_index(keys+["method","end"]).sort_index()
    menus = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(keys)
    binary = pd.read_csv(policy.HERE/"decisions.csv").query("width==2").groupby(keys)
    checks = {"paths":0,"moments":0,"scores":0}
    training = defaultdict(list)
    alldays = set()
    for key in menus.groups:
        days,members,codes,off,parents,branches = policy.plant.load(root,key,menus)
        idx = pd.MultiIndex.from_arrays((days,members),names=ids)
        if key[1]=="fit":
            alldays.update(days)
        def features(j,r,time):
            v,nh,do = parents[j,r,time-1]
            prev = parents[j,r,time-2]
            return np.array([np.round(v*.25),np.round(nh,2),np.round(do,2),
                             np.round(nh-prev[1],2),np.round(do-prev[2],2)])
        def physical(path):
            vals = []
            for end in policy.first.ENDS:
                a,n,d = path[:end].T
                vals.append([a.sum()/4,15*(n>4).sum(),15*(d>2).sum(),n.mean()])
            return vals
        raw = np.array([[physical(path) for path in arm] for arm in branches])
        neutral = np.array([physical(path) for path in off]).mean(axis=0)
        r = np.arange(len(days))
        def verify_cost(method,totals):
            for j,end in enumerate(policy.first.ENDS):
                v = totals[j]-neutral[j]
                rec = scores.loc[(*key,method,end)]
                np.testing.assert_allclose(np.r_[v,-100*v[0]/neutral[j,0]],
                                           rec[policy.first.FIELDS+["saving"]].to_numpy(float),atol=1e-8,rtol=0)
                checks["scores"]+=1
        blog = binary.get_group(key).set_index(ids).loc[idx]
        p = blog.p.to_numpy()
        bits = blog[["low_next","high_next","mid_next"]].to_numpy()[r,p]
        verify_cost("e643_binary",raw[2*p+bits,r].mean(axis=0))
        for method,fields in FEATURES.items():
            g = logs.get_group((*key,method)).set_index(ids).loc[idx]
            matches = defaultdict(list)
            for i,row in enumerate(g.itertuples()):
                t = 15+6*((codes[i]-1)//3) if codes[i] else 2
                eligible = branches[1::2,i,t+1,0]>branches[::2,i,t+1,0]
                flows = parents[:,i,t,0]
                category = ("single" if flows[1]==flows[0] else "low" if flows[2]==flows[0] else
                            "high" if flows[2]==flows[1] else "interior")
                assert row.category==category
                matches[(days[i],category,*eligible)].append(i)
                a,b = 0,0
                rule = rules.loc[method,row.cutoff]
                for minute in (45,60):
                    state = features(a,i,t+int(minute==60))[fields]
                    k = (method,row.cutoff,minute)
                    label = 0
                    if k in center_map:
                        c,s = center_map[k]
                        label = int(np.argmin(np.sum(((state-c)/s)**2,axis=1)))
                    if minute==45:
                        assert label==row.early_state
                        a = int(rule.early[label])
                    else:
                        assert label==row.late_state
                        b = int(rule.late[label])
                assert (a,b)==(row.parent,row.bit)
                checks["paths"]+=1
                if key[1]=="fit":
                    if flows[1]>flows[0]:
                        training[method,45].append((days[i],features(0,i,t)[fields]))
                    for j in range(3):
                        if flows[j] not in flows[:j] and eligible[j]:
                            training[method,60].append((days[i],features(j,i,t+1)[fields]))
            arms = 2*g.parent.to_numpy()+g.bit.to_numpy()
            verify_cost(method,raw[arms,r].mean(axis=0))
            if method=="both":
                total = np.zeros_like(neutral)
                for group in matches.values():
                    for a in arms[group]:
                        total += raw[a,group].mean(axis=0)
                verify_cost("matched",total/len(r))
    for (method,cutoff),rule in rules.iterrows():
        eligible = {d for d in alldays if pd.Timestamp(str(d))+pd.Timedelta(days=1)<pd.Timestamp(cutoff)}
        assert len(eligible)==rule.train_days
        for minute in (45,60):
            k = method,cutoff,minute
            pool = [(d,v) for d,v in training[method,minute] if d in eligible]
            if k not in centers.groups:
                assert len(set(d for d,_ in pool))<2 or len(set(tuple(v) for _,v in pool))<4
                continue
            dates,values = zip(*pool)
            c,s = center_map[k]
            v = np.stack(values)
            np.testing.assert_allclose(s,np.maximum(v.std(axis=0),[1]+[.01]*(v.shape[1]-1)),rtol=1e-10)
            labels = (((v[:,None]-c)/s)**2).sum(axis=-1).argmin(axis=1)
            for row in centers.get_group(k).itertuples():
                mask = labels==row.state
                assert row.paths==mask.sum() and row.days==len(set(np.array(dates)[mask]))
                np.testing.assert_allclose(c[row.state],v[mask].mean(axis=0),rtol=1e-8,atol=1e-7)
                checks["moments"]+=1
    print(checks)


if __name__=="__main__":
    run(Path(sys.argv[1]))
