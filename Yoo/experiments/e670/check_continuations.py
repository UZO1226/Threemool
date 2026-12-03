"""Replay both certificates and fractional dual bounds on independently constructed routes."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from continuations import HERE,ENDS,FIELDS,MENUS,policy
from episode_history import reached
from all_prefixes import sources,PROJECT
from check_history import sensor,physical


def routes(code,release,rule,center,scale,name):
    timing = np.where(code,15+6*((code-1)//3),2)
    free_second,free_last = MENUS[name]
    rr = np.arange(len(code))
    cols = []
    for p in range(3):
        v = np.stack([sensor(release[2*p,i],t+1) for i,t in enumerate(timing)])
        state = np.zeros(len(rr),int) if center is None else (((v[:,None]-center)/scale)**2).sum(axis=2).argmin(axis=1)
        trained = (int(rule.second)>>(3-state))%2
        for b in ((0,1) if free_second else (trained,)):
            branch = np.broadcast_to(2*p+b,rr.shape)
            current = release[branch,rr,timing+1]
            state75 = 2*(current[:,1]>3.2)+(current[:,2]>2)
            induced = (int(rule["last"])>>(3-state75))%2
            for tail in ((0,1) if free_last else (induced,)):
                cols.append(2*branch+tail)
    return np.stack(cols,axis=1)


def run(root):
    inputs = reached.logs()
    rules = pd.read_csv(HERE.parent/"e667/rules.csv").query("mode=='base'").set_index("cutoff")
    by = ["seed","stage","menu","scope"]
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(by+["world","kind","end"])
    dual = pd.read_csv(HERE/"dual.csv").groupby(by)
    choices = pd.read_csv(HERE/"choices.csv").groupby(by+["world"])
    bounds = pd.read_csv(HERE/"bounds.csv").set_index(by)
    cent = pd.read_csv(HERE.parent/"e656/centers.csv").query("method=='expanded' and minute==60").groupby("cutoff")
    data = {}
    for key in inputs[0].groups:
        day,member,code,_,off,release,_ = sources(root,key,inputs)
        with np.load(root/PROJECT/f"s{key[0]}"/f"{key[1]}_{key[2]}.npz") as f:
            paths = np.stack((release,f["traces"]),axis=1).reshape(12,*off.shape)
        dates = pd.Series(pd.to_datetime(day))
        week = dates.dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d") if key[1]=="fit" else pd.Series("2021-07-26",index=dates.index)
        for name in MENUS:
            arms = np.empty((len(day),3*2**sum(MENUS[name])),int)
            for date,idx in week.groupby(week).indices.items():
                rule = rules.loc[date]
                c = s = None
                if date in cent.groups and rule.train_days>=2:
                    g = cent.get_group(date).sort_values("state")
                    c = np.stack([np.fromstring(v,sep="|") for v in g.center])
                    s = np.fromstring(g.scale.iloc[0],sep="|")
                arms[idx] = routes(code[idx],release[:,idx],rule,c,s,name)
            vals = []
            bases = []
            for end in ENDS:
                zero = physical(off,end)
                effect = physical(paths,end)[arms,np.arange(len(day))[:,None]]-zero[:,None]
                vals.append(effect)
                bases.append(zero[:,0].mean())
            data[*key,name] = arms,np.stack(vals,axis=2),bases,pd.MultiIndex.from_arrays([day,member],names=policy.ID)
    for key,rec in bounds.iterrows():
        seed,stage,name,scope = key
        worlds = ("raw","refit") if scope=="paired" else (scope,)
        weighted = []
        actual = []
        shadow = dual.get_group(key).set_index(["world","end","field"])
        for w in worlds:
            arms,v,base,idx = data[seed,stage,w,name]
            g = choices.get_group((*key,w))
            r = idx.get_indexer(pd.MultiIndex.from_frame(g[policy.ID]))
            assert min(r)>=0 and not g.duplicated(policy.ID+["rank"]).any()
            np.testing.assert_array_equal(arms[r,g["rank"]],g.arm)
            prob = np.zeros(arms.shape)
            prob[r,g["rank"]] = g.prob
            assert prob.min()>=-1e-8
            np.testing.assert_allclose(prob.sum(axis=1),1,atol=1e-8,rtol=0)
            pure = np.zeros(arms.shape)
            pure[r,g["rank"]] = g.integer
            np.testing.assert_array_equal(pure.sum(axis=1),int(rec.integer))
            for kind,p in (("fractional",prob),("integer",pure)):
                if kind=="integer" and not rec.integer:
                    continue
                out = (p[:,:,None,None]*v).sum(axis=1).mean(axis=0)
                for j,end in enumerate(ENDS):
                    instant = metrics.loc[(*key,w,kind,end)]
                    saved = -100*out[j,0]/base[j]
                    np.testing.assert_allclose(instant[FIELDS+["saving"]].to_numpy(float),np.r_[out[j],saved],atol=1e-8,rtol=0)
                    if kind=="fractional":
                        actual.append((np.r_[-saved,out[j,1:]]-policy.LIMIT)/policy.SCALE)
            v = v.copy()
            v[...,0] *= 100/np.array(base)
            q = np.array([[shadow.loc[w,end,field].dual for field in FIELDS] for end in ENDS])
            normalized = (v-policy.LIMIT)/policy.SCALE
            weighted.append((normalized*q).sum(axis=(2,3)))
        np.testing.assert_allclose(shadow.dual.sum(),1,atol=1e-8,rtol=0)
        assert shadow.dual.min()>=-1e-8
        hi,lo = np.max(actual),np.stack(weighted).sum(axis=0).min(axis=1).mean()
        np.testing.assert_allclose([hi,lo],[rec.upper,rec.lower],atol=1e-7,rtol=0)
        assert (hi<=1e-8) if rec.fractional else (lo>1e-8)
    print(f"Verified {len(bounds)} joint feasibility cases and {len(metrics)} physical endpoints.")


if __name__=="__main__":
    run(Path(sys.argv[1]))
