"""Learn when to select higher first flow using paired costs of executable continuations."""
from argparse import ArgumentParser
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e590 import early
from e621 import recover as rec
from e625 import first

FEATURES=[*rec.part.FIELDS,"average_nh","average_flow","gap"]
METHODS=("table","e621","low","high","constant","sensor","matched")


@dataclass
class Branches:
    frame: pd.DataFrame
    low: np.ndarray
    high: np.ndarray
    original: np.ndarray
    table: np.ndarray
    full: np.ndarray
    base: np.ndarray


def first_flow(actions,r,parent,program,action):
    rule=early.RULES[8*(program//8)+action-1]
    prefix=0
    for j,mode in enumerate(rule[:2]):
        low,high,base=actions[(1<<j)-1+prefix,r,[0,1,4]]
        desired=(parent>>j)&1
        if low!=high:
            if j==0 and mode:
                desired=mode-1
            elif j==1:
                desired=int(base==low if mode else base==high)
        prefix=early.authority.dose.allowed_action(desired,(),parent,prefix,j)
    return high if prefix&2 else low


def load(root):
    cases=rec.load(root)
    predict=rec.forecast(cases,methods=("current","history"))
    old=pd.read_csv(rec.HERE/"decisions.csv").query("method=='history'").set_index(rec.KEY+rec.ID)
    banks={}
    for key,(g,labels,full,_,base) in cases.items():
        seed,stage,world=key
        with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
            actions=f["actions"]
        with np.load(root/first.prefix.PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
            np.testing.assert_array_equal(labels,f["labels"])
            np.testing.assert_array_equal(g.day,f["day"])
            np.testing.assert_array_equal(g.member,f["member"])
            t=np.where(f["code"],15+6*((f["code"]-1)//3),0)
            actual=f["original"][:,np.arange(len(g)),t,0].T
        low,high,original=labels[:,0].copy(),labels[:,0].copy(),labels[:,0].copy()
        lower,upper=np.zeros(len(g)),np.zeros(len(g))
        for r,row in g.dropna(subset=["parent"]).iterrows():
            menu=np.unique(labels[r])
            supply={a:first_flow(actions,r,int(row.parent),int(row.program),int(a)) for a in menu}
            np.testing.assert_array_equal([supply[a] for a in labels[r]],actual[r])
            lower[r],upper[r]=min(supply.values()),max(supply.values())
            assert len(set(supply.values()))<=2
            cutoff=rec.part.late.gate.monday(np.datetime64(row.day if stage=="fit" else g.day.min(),"D"))
            estimates=predict(cutoff,int(row.parent),row[rec.FEATURES].to_numpy(float))
            v,air=rec.scores(estimates,"history",labels[r,0])[:2] if estimates else (np.zeros(9),np.zeros(9))
            order=sorted(menu,key=lambda a:(v[a],air[a],a!=labels[r,0],a))
            low[r]=next(a for a in order if supply[a]==lower[r])
            high[r]=next(a for a in order if supply[a]==upper[r])
            original[r]=order[0]
            assert original[r]==old.loc[(*key,row.day,row.member),"selected"]
        banks[key]=Branches(g.assign(gap=upper-lower,lower=lower,upper=upper),low,high,original,labels[:,0],full,base)
    return banks


@dataclass(frozen=True)
class Rule:
    field:str
    value:float=0.
    above:bool=True

    def high(self,g):
        if self.field in ("high","low"):
            return (g.gap.to_numpy()>0)&(self.field=="high")
        above=g[self.field].to_numpy()>self.value
        return (g.gap.to_numpy()>0)&(above==self.above)


def train(banks,cutoff):
    parts,low,difference=[],[],[]
    for (_,stage,_),b in banks.items():
        if stage!="fit":
            continue
        use=b.frame.day.to_numpy(dtype="datetime64[D]")+1<cutoff
        if len(np.unique(b.frame.day[use]))<2:
            return Rule("low"),Rule("low"),[]
        rr=np.flatnonzero(use)
        lo=b.full[rr,b.low[rr],:2].copy()
        hi=b.full[rr,b.high[rr],:2].copy()
        for data in (lo,hi):
            data[...,0]*=100/b.base[rr,:2,0].mean(axis=0)
            data/=len(rr)
        low.append(lo.sum(axis=0))
        difference.append(hi-lo)
        parts.append(b.frame.iloc[rr])
    data=pd.concat(parts,ignore_index=True)
    usable=data.query("gap>0")
    days=sorted(set(data.day))
    limits=rec.part.LIMIT
    scale=rec.part.late.tree.SCALE
    def score(rule):
        high=rule.high(data)
        if high.any():
            valid=data.loc[high].groupby("world").day.nunique().reindex(rec.mixture.WORLDS,fill_value=0)
            if valid.min()<2:
                return (np.inf,np.inf,len(data),1)
        per_case=np.split(high,np.cumsum([len(g) for g in parts])[:-1])
        result=np.concatenate([base+d[sel].sum(axis=0) for base,d,sel in zip(low,difference,per_case)])
        violation,air=rec.part.late.tree.direct.scores((result-limits)/scale)
        return float(violation),float(air),int(high.sum()),int(rule.field not in ("low","high"))
    constants=[Rule("low"),Rule("high")]
    simple=min(constants,key=score)
    options=[simple]
    if len(usable):
        for field in FEATURES:
            for x in np.unique(np.quantile(usable[field],[.25,.5,.75])):
                options.extend(Rule(field,float(x),a) for a in (False,True))
    return simple,min(options,key=score),days


def run(root,pilot):
    banks=load(root)
    records,metrics,bounds=[],[],[]
    cache=lru_cache(None)(lambda cutoff:train(banks,cutoff))
    ref=pd.read_csv(rec.HERE/"metrics.csv").set_index(rec.KEY+["method","end"])
    previous=pd.read_csv(first.HERE/"bounds.csv").query("region=='all' and correction").set_index(rec.KEY+["method"])
    for key,b in banks.items():
        seed,stage,world=key
        if pilot and seed!=11:
            continue
        g=b.frame
        rr=np.arange(len(g))
        select={m:np.zeros(len(g),bool) for m in ("constant","sensor")}
        date0=g.day.min()
        for day,ids in g.groupby("day").indices.items():
            cutoff=rec.part.late.gate.monday(np.datetime64(day if stage=="fit" else date0,"D"))
            constant,rule,past=cache(cutoff)
            for name,r in (("constant",constant),("sensor",rule)):
                select[name][ids]=r.high(g.iloc[ids])
            for i in ids:
                records.append(dict(zip(rec.KEY,key))|dict(day=day,member=g.member.iat[i],cutoff=str(cutoff),
                       training_days="|".join(past),lower=g.lower.iat[i],upper=g.upper.iat[i],low_id=b.low[i],high_id=b.high[i],
                       original=b.original[i],constant=constant.field,field=rule.field,threshold=rule.value,above=rule.above,
                       sensor_high=select["sensor"][i],sensor_value=g[rule.field].iat[i] if rule.field in FEATURES else np.nan))
        chosen=dict(table=b.table,e621=b.original,low=b.low,high=b.high,
                    **{s:np.where(h,b.high,b.low) for s,h in select.items()})
        probs={m:np.eye(9)[a] for m,a in chosen.items()}
        match=probs["low"].copy()
        for _,ids in g.groupby("day").indices.items():
            two=ids[g.gap.to_numpy()[ids]>0]
            if len(two):
                rate=select["sensor"][two].mean()
                match[two]=(1-rate)*probs["low"][two]+rate*probs["high"][two]
        probs["matched"]=match
        with np.load(root/first.prefix.PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
            traces=np.concatenate((f["original"],f["adjusted"]))
            labels=f["labels"]
            cost=first.prefix.step.capacity.contributions(traces,f["neutral"])
            step=np.where(f["code"],15+6*((f["code"]-1)//3),0)
            flow=traces[:,rr,step,0].T
            separate=np.concatenate([((np.stack([first.costs(tr,e) for tr in traces],axis=1)-first.costs(f["neutral"],e)[:,None])
                       *np.array([100/first.costs(f["neutral"],e)[:,0].mean(),1,1,1])/len(rr)) for e in first.ENDS],axis=2)
        for method,p in probs.items():
            ids=dict(zip(rec.KEY,key))|dict(method=method)
            rows=list(rec.mixture.metric_rows(b.full,b.base,p,ids))
            metrics.extend(rows)
            if method in ("table","e621"):
                for row in rows:
                    cols=[*first.FIELDS,"saving"]
                    old=ref.loc[(*key,"history" if method=="e621" else "table",row["end"])]
                    np.testing.assert_allclose([row[c] for c in cols],old[cols].to_numpy(float),rtol=0,atol=1e-8)
            if method not in ("low","high","e621","constant","sensor"):
                continue
            rank=(labels==chosen[method][:,None]).argmax(axis=1)
            assert (labels[rr,rank]==chosen[method]).all()
            changed=flow!=flow[rr,rank,None]
            _,n=first.count_edits(cost,separate,changed,rank,True)
            if method in ("low","high","e621"):
                value=previous.loc[(*key,"history" if method=="e621" else method),"minimum"]
                np.testing.assert_allclose(np.nan if n is None else n,value)
            bounds.append(ids|dict(minimum=n,possible=n==0))
    result=pd.DataFrame(metrics)
    print(result.query("end==120").groupby(["method","stage"]).agg(passed=("half","sum"),saving=("saving","mean")).round(3).to_string())
    if not pilot:
        for name,data in (("metrics",result),("decisions",records),("bounds",bounds)):
            pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.root,args.pilot)
