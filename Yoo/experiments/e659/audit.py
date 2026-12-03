"""Rebuild inflow routing, matched controls and hindsight witnesses in original units."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from load_split import HERE,cap,fb,policy


def run(root):
    rules = pd.read_csv(HERE/"rules.csv",dtype={"early":str,"late":str}).set_index(["mode","cutoff"])
    bounds = pd.read_csv(HERE/"bounds.csv",dtype={"early":str,"late":str}).set_index(["mode","scope"])
    logs = pd.read_csv(HERE/"decisions.csv")
    for (mode,cut),rec in rules.iterrows():
        earlier = logs[(logs.stage=="fit") & (pd.to_datetime(logs.day)+pd.Timedelta(days=1)<pd.Timestamp(cut))]
        events = earlier.dropna(subset=["slot"]).drop_duplicates(["day","slot"])
        expected = events[mode].median() if events.day.nunique()>=2 else np.inf
        np.testing.assert_allclose(rec.threshold,expected)
        assert earlier.day.nunique()==rec.days
    grouped = logs.groupby(policy.KEY+["mode"])
    table = pd.read_csv(HERE/"metrics.csv").set_index(policy.KEY+["mode","control","end"])
    centers = pd.read_csv(HERE.parent/"e656/centers.csv").query("method=='expanded'").groupby(["cutoff","minute"])
    centers = {k:(np.stack([np.fromstring(c,sep="|") for c in g.sort_values("state").center]),
                  np.fromstring(g.scale.iloc[0],sep="|")) for k,g in centers}
    menu = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    feedback = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    physical_inlet = pd.read_pickle(root/"e139/main/prefix108/prepared/data.pkl")["data"]
    checks = []
    for key in menu.groups:
        day,member,paths,off,_,_ = fb.prev.options.cell(root,key,menu,feedback)
        _,_,code,_,_,_ = policy.plant.load(root,key,menu)
        idx = pd.MultiIndex.from_arrays([day,member],names=policy.ID)
        for mode in ("flow","load"):
            g = grouped.get_group((*key,mode)).set_index(policy.ID).loc[idx].reset_index()
            programs = {name:[] for name in ("policy",key[1],"both")}
            shuffle = {}
            for i,row in enumerate(g.itertuples()):
                t = 15+6*((code[i]-1)//3) if code[i] else 2
                signal = np.nan
                if code[i]:
                    assert t==row.slot
                    event = physical_inlet.loc[row.day].iloc[t]
                    flow,concentration = np.float32(event.q_in/1000),np.float32(event.inf_s_nh/50)
                    signal = float(flow) if mode=="flow" else float(flow)*float(concentration)
                    np.testing.assert_allclose([row.flow,row.load],[flow,float(flow)*float(concentration)],rtol=1e-12)
                else:
                    assert np.isnan(row.slot) and np.isnan(row.flow) and np.isnan(row.load)
                    assert (paths[fb.prev.MENU,i]==paths[0,i]).all()
                def state(date,minute,path,time):
                    if (date,minute) not in centers:
                        return 0
                    v,n,o = path[time-1]
                    prev = path[time-2]
                    obs = np.r_[np.round(v/4),np.round([n,o,n-prev[1],o-prev[2]],2)]
                    c,s = centers[date,minute]
                    return (((obs-c)/s)**2).sum(axis=1).argmin()
                for scope in programs:
                    cut = row.cutoff if scope=="policy" else cap.CUTOFF
                    rule = rules.loc[mode,cut] if scope=="policy" else bounds.loc[mode,scope]
                    k = state(cut,45,paths[0,i],t)
                    split = rule.split if scope=="policy" else rule.state
                    new = 4 if k==split and signal>rules.loc[(mode,cut),"threshold"] else k
                    parent = int(rule.early[new])
                    arm = 9 if parent==3 else 2*parent+int(rule.late[state(cut,60,paths[2*parent,i],t+1)])
                    if scope=="policy":
                        assert row.state==k and row.bin==new and fb.prev.MENU[row.arm]==arm
                        assert row.novel==bool(arm==9 and (paths[:6,i,:,0]!=paths[9,i,:,0]).any(axis=1).all())
                    programs[scope].append(arm)
                flags = tuple(paths[1:6:2,i,t+1,0]>paths[:6:2,i,t+1,0])
                shuffle.setdefault((row.day,row.category,flags),[]).append(i)
            for end in policy.first.ENDS:
                def cost(trace):
                    a,n,o = np.moveaxis(trace[...,:end,:],-1,0)
                    return np.stack((a.sum(axis=-1)/4,15*(n>4).sum(axis=-1),15*(o>2).sum(axis=-1),n.mean(axis=-1)),axis=-1)
                raw,base = cost(paths),cost(off).mean(axis=0)
                means = {k:raw[v,np.arange(len(day))].mean(axis=0) for k,v in programs.items()}
                random = np.zeros(4)
                for group in shuffle.values():
                    for source in group:
                        random += raw[programs["policy"][source],group].mean(axis=0)
                means["matched"] = random/len(day)
                for scope,v in means.items():
                    diff = v-base
                    saving = -100*diff[0]/base[0]
                    ok = bool(saving>=.5-1e-9 and (diff[1:]<=policy.LIMIT[1:]+1e-9).all())
                    if scope in ("policy","matched"):
                        rec = table.loc[(*key,mode,scope,end)]
                        np.testing.assert_allclose(rec[policy.first.FIELDS+["saving"]].to_numpy(float),np.r_[diff,saving],atol=1e-8)
                        assert rec.half==ok
                    else:
                        checks.append(dict(mode=mode,scope=scope,seed=key[0],ok=ok))
    verified = pd.DataFrame(checks).groupby(["mode","scope","seed"]).ok.all().groupby(["mode","scope"]).sum()
    np.testing.assert_array_equal(verified,bounds.loc[verified.index,"common"])
    print(f"Verified both stage decisions, {len(table)} physical metrics and six hindsight witnesses.")


if __name__=="__main__":
    run(Path(sys.argv[1]))
