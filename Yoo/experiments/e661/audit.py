"""Check date support, causal leaf decisions, physical endpoints and oracle witnesses."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sensor_tree import HERE,cap,fb,policy


def sense(trace,t):
    v,n,o = trace[t-1]
    prev = trace[t-2]
    return np.r_[np.round(v/4),np.round([n,o,n-prev[1],o-prev[2]],2)]


def run(root,*,additional=None,output=HERE):
    rules = pd.read_csv(output/"rules.csv",dtype={"early":str}).set_index(["mode","cutoff"])
    ceiling = pd.read_csv(output/"bounds.csv",dtype={"early":str}).set_index("scope")
    centers = pd.read_csv(HERE.parent/"e656/centers.csv").query("method=='expanded' and minute==60").groupby("cutoff")
    centers = {k:(np.stack([np.fromstring(c,sep="|") for c in g.sort_values("state").center]),
                  np.fromstring(g.scale.iloc[0],sep="|")) for k,g in centers}
    logs = pd.read_csv(output/"decisions.csv").groupby(policy.KEY+["mode"])
    table = pd.read_csv(output/"metrics.csv").set_index(policy.KEY+["mode","control","end"])
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    fb_logs = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    train_obs,train_dates,witnesses = [],[],[]
    for key in calendar.groups:
        d,m,paths,off,_,_ = fb.prev.options.cell(root,key,calendar,fb_logs)
        _,_,code,_,_,_ = policy.plant.load(root,key,calendar)
        idx = pd.MultiIndex.from_arrays((d,m),names=policy.ID)
        for mode in ("joint","fixed"):
            g = logs.get_group((*key,mode)).set_index(policy.ID).loc[idx].reset_index()
            programs = {"policy":[]}
            if mode=="joint":
                programs.update({key[1]:[],"both":[]})
            shuffle = {}
            for i,row in enumerate(g.itertuples()):
                t = 15+6*((code[i]-1)//3) if code[i] else 2
                v = sense(paths[0,i],t)
                if additional is not None:
                    v = np.r_[v,additional.loc[(*key,row.day,row.member)].to_numpy()]
                if key[1]=="fit" and mode=="joint" and code[i]:
                    train_obs.append(v)
                    train_dates.append(d[i])
                for scope in programs:
                    date = row.cutoff if scope=="policy" else cap.CUTOFF
                    rec = rules.loc[mode,date] if scope=="policy" else ceiling.loc[scope]
                    nodes = json.loads(rec.tree)
                    def right(node):
                        return int(node[0]>=0 and v[node[0]]>node[1])
                    branch = right(nodes[0])
                    leaf = 2*branch + right(nodes[branch+1])
                    parent = int(rec.early[leaf])
                    arm = 9
                    if parent<3:
                        k = 0
                        if date in centers:
                            c,s = centers[date]
                            k = np.sum(((sense(paths[2*parent,i],t+1)-c)/s)**2,axis=1).argmin()
                        arm = 2*parent+((int(rec.late)>>(3-k))&1)
                    if scope=="policy":
                        assert leaf==row.leaf and fb.prev.MENU[row.arm]==arm
                        assert row.novel==bool(arm==9 and (paths[:6,i,:,0]!=paths[9,i,:,0]).any(axis=1).all())
                    programs[scope].append(arm)
                flags = tuple(paths[1:6:2,i,t+1,0]>paths[:6:2,i,t+1,0])
                shuffle.setdefault((row.day,row.category,flags),[]).append(i)
            for end in policy.first.ENDS:
                def cost(trace):
                    flow,n,o = np.moveaxis(trace[...,:end,:],-1,0)
                    return np.stack((flow.sum(axis=-1)/4,15*(n>4).sum(axis=-1),15*(o>2).sum(axis=-1),n.mean(axis=-1)),axis=-1)
                raw,base = cost(paths),cost(off).mean(axis=0)
                means = {k:raw[v,np.arange(len(d))].mean(axis=0) for k,v in programs.items()}
                rand = np.zeros(4)
                for group in shuffle.values():
                    for source in group:
                        rand += raw[programs["policy"][source],group].mean(axis=0)
                means["matched"] = rand/len(d)
                for scope,mean in means.items():
                    diff = mean-base
                    saving = -100*diff[0]/base[0]
                    ok = bool(saving>=.5-1e-9 and (diff[1:]<=policy.LIMIT[1:]+1e-9).all())
                    if scope in ("policy","matched"):
                        rec = table.loc[(*key,mode,scope,end)]
                        np.testing.assert_allclose(rec[policy.first.FIELDS+["saving"]].to_numpy(float),np.r_[diff,saving],atol=1e-8)
                        assert rec.half==ok
                    else:
                        witnesses.append(dict(scope=scope,seed=key[0],ok=ok))
    measured = pd.DataFrame(witnesses).groupby(["scope","seed"]).ok.all().groupby("scope").sum()
    np.testing.assert_array_equal(measured,ceiling.loc[measured.index,"common"])
    obs = np.array(train_obs)
    dates = np.array(train_dates,dtype="datetime64[D]")
    for (mode,date),rec in rules.iterrows():
        tree = json.loads(rec.tree)
        present = dates+1<np.datetime64(date)
        branches = [present]
        for j,(feature,cut) in enumerate(tree):
            mask = branches[j]
            hit = np.zeros(len(dates),bool)
            if feature>=0:
                assert np.isclose(cut,np.median(obs[mask,feature]),atol=1e-10)
                hit = obs[:,feature]>cut
                assert all(len(np.unique(dates[mask & side]))>=2 for side in (hit,~hit))
            if j==0:
                branches += [mask & ~hit,mask & hit]
    print(f"Verified selected cuts, {len(logs.obj)} reached actions, {len(table)} physical endpoints and three oracle witnesses.")


if __name__=="__main__":
    run(Path(sys.argv[1]))
