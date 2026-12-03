"""Measure the attainable benefit of selectively replacing the binary policy's first action."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e643 import two_stage as policy

first, plant = policy.first, policy.plant
KEY, ID = policy.KEY, policy.ID


def run(root, pilot):
    source = pd.read_csv(policy.HERE/"decisions.csv").query("width==2").groupby(KEY)
    menus = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(KEY)
    metrics = pd.read_csv(policy.HERE/"metrics.csv").query("width==2 and method=='sensor'").set_index(KEY+["end"])
    upper = pd.read_csv(policy.HERE/"bounds.csv").query("width==2").set_index(KEY)
    free = pd.read_csv(HERE.parent/"e642/bounds.csv").query("first_count==3 and tail=='free'").set_index(KEY)
    records, bounds, picks, endpoints = [], [], [], []
    for key,g in source:
        if pilot and key[0]!=11:
            continue
        days,members,code,off,parents,tr = plant.load(root,key,menus)
        index = pd.MultiIndex.from_arrays([days,members],names=ID)
        g = g.set_index(ID).loc[index]
        tag = dict(zip(KEY,key))
        rr = np.arange(len(g))
        t = np.where(code,15+6*((code-1)//3),0)
        p = g.p.to_numpy()
        bits = g[["low_next","high_next","mid_next"]].to_numpy(int)
        arms = 2*np.arange(3)+bits
        initial = arms[rr,p]
        mid = arms[:,2]
        flows = parents[:,rr,t,0].T
        distinct = (flows[:,2]>flows[:,0]+1e-6)&(flows[:,2]<flows[:,1]-1e-6)
        changed = flows[:,2]!=flows[rr,p]
        np.testing.assert_array_equal(tr[initial[~changed],rr[~changed]],tr[mid[~changed],rr[~changed]])
        costs = first.prefix.step.capacity.contributions(tr,off)
        raw = []
        diffs = {}
        for j,end in enumerate(first.ENDS):
            base = first.costs(off,end).mean(axis=0)
            terms = np.stack([first.costs(path,end) for path in tr],axis=1)
            difference = terms[rr,mid]-terms[rr,initial]
            for i,field in enumerate(first.FIELDS):
                diffs[f"{field}_{end}"] = difference[:,i]
            v = terms[rr,initial].mean(axis=0)-base
            expected = metrics.loc[(*key,end),first.FIELDS+["saving"]]
            np.testing.assert_allclose(np.r_[v,-100*v[0]/base[0]],expected.to_numpy(float),atol=1e-8,rtol=0)
            z = (terms-base)/len(rr)
            z[...,0] *= 100/base[0]
            raw.append(z)
        independent = np.concatenate(raw,axis=2)
        records.append(g.reset_index()[ID+KEY].assign(original=p,original_flow=flows[rr,p],mid_flow=flows[:,2],
                       changed=changed,interior=distinct,**diffs))
        active = {"keep":[p], "interior":[p,np.where(distinct,2,p)], "mid":[p,np.full(len(rr),2)],
                  "all":[p,np.full(len(rr),2),1-p]}
        for name, choices in active.items():
            for tail in ("policy","free"):
                ids = []
                for branch in choices:
                    a = arms[rr,branch]
                    ids.append(a)
                    if tail=="free":
                        ids.append(2*branch+1-bits[rr,branch])
                ranks = np.stack(ids,axis=1)
                assert np.array_equal(ranks[:,0],initial)
                penalty = flows[rr[:,None],ranks//2] != flows[rr,p,None]
                cost = costs[rr[:,None],ranks]
                pick,n = first.prefix.omissions.solve(cost,penalty)
                check = first.verify.replacements(independent[rr[:,None],ranks],np.ones_like(penalty),penalty)
                assert n==check
                possible = pick is not None
                ident = tag|dict(menu=name,tail=tail)
                bounds.append(ident|dict(possible=possible,min_first_edits=n))
                if name=="keep":
                    ref = upper.loc[key,"possible"] if tail=="free" else metrics.loc[key,"half"].all()
                    assert ref==possible
                if name=="all" and tail=="free":
                    assert possible==free.loc[key,"possible"]
                if possible:
                    chosen = ranks[rr,pick]
                    assert penalty[rr,pick].sum()==n
                    for end in first.ENDS:
                        base = first.costs(off,end).mean(axis=0)
                        d = first.costs(tr[chosen,rr],end).mean(axis=0)-base
                        saving = -100*d[0]/base[0]
                        assert saving>=.5-1e-8 and (d[1:]<=policy.LIMIT[1:]+1e-8).all()
                        endpoints.append(ident|dict(end=end,saving=saving)|dict(zip(first.FIELDS,d)))
                    picks.extend(ident|dict(day=day,member=m,arm=a) for day,m,a in zip(days,members,chosen))
    table = pd.DataFrame(bounds)
    wide = table.pivot(index=KEY,columns=["tail","menu"],values="possible")
    for tail in ("policy","free"):
        for a,b in zip(active,list(active)[1:]):
            assert (wide[tail,a]<=wide[tail,b]).all()
    for name in active:
        assert (wide["policy",name]<=wide["free",name]).all()
    seeds = table.groupby(["menu","tail","seed","stage"]).possible.all().unstack("stage")
    seeds["joint"] = seeds.all(axis=1)
    print(seeds.groupby(["menu","tail"]).sum())
    if not pilot:
        for name,data in (("bounds",table),("by_seed",seeds.reset_index()),("pairs",pd.concat(records)),
                          ("metrics",endpoints),("witness",picks)):
            pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.root,args.pilot)
