"""Replay the selected threshold rules against observed histories and original volume integrals."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from two_stage import HERE,KEY,ID,FIELDS,LIMIT,first,plant


def unpack(saved, prefix):
    field = saved[prefix+"field"]
    cuts = tuple(float(s) for s in saved[prefix+"cuts"].split("|") if s)
    actions = tuple(int(s) for s in saved[prefix+"arms"].split("|"))
    return field,cuts,actions


def decide(rule,sensors):
    field,cuts,actions = rule
    if field=="constant":
        return actions[0]
    return actions[sum(sensors[FIELDS.index(field)]>c for c in cuts)]


def physical(tr,end):
    air,nh,do = tr[:end].T
    return np.array([.25*air.sum(),15*np.count_nonzero(nh>4),15*np.count_nonzero(do>2),nh.mean()])


def run(root):
    logs = pd.read_csv(HERE/"decisions.csv").groupby(KEY+["width"])
    rules = pd.read_csv(HERE/"rules.csv",keep_default_na=False).set_index(["cutoff","width"])
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(KEY+["width","method","end"]).sort_index()
    bounds = pd.read_csv(HERE/"bounds.csv").set_index(KEY+["width"])
    previous = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(KEY)
    fit_days,checking = set(),set()
    early,late,cap_choices = [],[],[]
    for key in previous.groups:
        day,member,code,off,base,tr = plant.load(root,key,previous)
        idx = pd.MultiIndex.from_arrays([day,member],names=ID)
        local = logs.get_group((*key,3)).set_index(ID).loc[idx]
        (fit_days if key[1]=="fit" else checking).update(day)
        raw = np.stack([[np.stack([physical(path,end) for end in first.ENDS]) for path in arm] for arm in tr])
        neutral = np.stack([[physical(path,end) for end in first.ENDS] for path in off]).mean(axis=0)
        arms = {w:np.zeros((len(day),3),int) for w in (2,3)}
        for width in (2,3):
            g = logs.get_group((*key,width)).set_index(ID).loc[idx]
            for r in range(len(day)):
                t = (15+6*((int(code[r])-1)//3)) if code[r] else 1
                fp = base[:,r,t,0]
                def obs(path,time,gap):
                    flow,nh,oxygen = path[r,time-1]
                    return [.25*flow,nh,oxygen,gap]
                x = obs(base[0],t,fp[1]-fp[0])
                if width==3 and key[1]=="fit" and fp[1]>fp[0]:
                    early.append((day[r],*x))
                rule = rules.loc[(g.cutoff.iloc[r],width)]
                p = decide(unpack(rule,"first_"),x)
                assert p == g.p.iloc[r]
                for j,name in enumerate(("low_next","high_next","mid_next")):
                    l,h = tr[2*j:2*j+2,r,t+1,0]
                    y = obs(base[j],t+1,h-l)
                    if width==3 and key[1]=="fit" and h>l and fp[j] not in fp[:j]:
                        late.append((day[r],*y))
                    bit = decide(unpack(rule,"second_"),y)
                    if bit<0:
                        bit = int(h!=l and h==base[j,r,t+1,0])
                    assert bit == g[name].iloc[r]
                    arms[width][r,j] = 2*j+bit
                    if width==3 and key[1]=="check" and j==p and h>l:
                        step = t+1
                        prev_air = base[j,r,step-1,0]
                        nh = float(np.float32(base[j,r,step-1,1]))
                        prev_nh = float(np.float32(base[j,r,step-2,1]))
                        nominal = np.clip(prev_air+4000*(nh-prev_nh)+1600*(nh-3.2),0,9000)
                        requested = abs(np.clip(nominal-base[j,r,step,0],-450.,450.))
                        cap_choices.append(dict(seed=key[0],world=key[2],day=day[r],member=member[r],
                                                gap=h-l,requested_gap=requested,high=bit))
            rr = np.arange(len(day))
            path = arms[width][rr,g.p.to_numpy()]
            sums = {"sensor":raw[path,rr].sum(axis=0)}
            if width==3:
                matched = np.zeros_like(neutral)
                for members in g.groupby([day,g.category.to_numpy()]).indices.values():
                    counts = np.bincount(g.p.to_numpy()[members],minlength=3)
                    for j,n in enumerate(counts):
                        matched += raw[arms[width][members,j],members].sum(axis=0)*n/len(members)
                sums["matched"] = matched
            for name,s in sums.items():
                vals = s/len(rr)-neutral
                for j,end in enumerate(first.ENDS):
                    row = metrics.loc[(*key,width,name,end)]
                    saving = -100*vals[j,0]/neutral[j,0]
                    np.testing.assert_allclose(row[first.FIELDS+["saving"]].to_numpy(float),np.r_[vals[j],saving],atol=1e-8,rtol=0)
                    assert row.half==(saving>=.5-1e-9 and (vals[j,1:]<=LIMIT[1:]+1e-9).all())
            if metrics.loc[(*key,width,"sensor"),"half"].all():
                assert bounds.loc[(*key,width),"possible"]
    for (cutoff,width),r in rules.iterrows():
        eligible = {d for d in fit_days if np.datetime64(d)+1<np.datetime64(cutoff)}
        assert len(eligible)==r.days
        for prefix,rows,q in (("first_",early,[1/3,2/3]),("second_",late,[.5])):
            field,cuts,_ = unpack(r,prefix)
            if field!="constant":
                v = [x[1+FIELDS.index(field)] for x in rows if x[0] in eligible]
                np.testing.assert_allclose(cuts,np.quantile(v,q),rtol=0,atol=1e-9)
    for (*_,stage,world,width),g in logs:
        d = pd.to_datetime(g.day if stage=="fit" else pd.Series([min(checking)]*len(g)))
        want = (d-pd.to_timedelta(d.dt.weekday,unit="D")).dt.strftime("%Y-%m-%d")
        np.testing.assert_array_equal(g.cutoff,want)
    pd.DataFrame(cap_choices).to_csv(HERE/"check_gaps.csv",index=False)
    print(f"Verified {len(rules)} chronological rules, 2,400 first selections, their conditional tails and {len(metrics)} physical endpoints.")


if __name__=="__main__":
    run(Path(sys.argv[1]))
