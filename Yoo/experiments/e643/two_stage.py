"""Learn chronological two-stage sensor rules over six directly replayed trajectories."""
from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parent/"e642"))
from e642 import report as plant

first = plant.first
KEY,ID = first.KEY,first.ID
LIMIT = np.array([-.5,0,0,.05])
SCALE = np.array([.5,15,15,.05])
FIELDS = ("volume","nh","do","gap")


@dataclass(frozen=True)
class Rule:
    field: int
    cuts: tuple
    actions: tuple

    def apply(self, x):
        if self.field==-1:
            return np.full(x.shape[:-1],self.actions[0],int)
        bins = np.searchsorted(self.cuts,x[...,self.field],side="left")
        return np.asarray(self.actions)[bins]

    def record(self,prefix):
        return {prefix+"field":"constant" if self.field<0 else FIELDS[self.field],
                prefix+"cuts":"|".join(map(repr,map(float,self.cuts))),prefix+"arms":"|".join(map(str,self.actions))}


@dataclass
class Data:
    frame: pd.DataFrame
    x: np.ndarray
    y: np.ndarray
    unique: np.ndarray
    base_bit: np.ndarray
    delta: np.ndarray
    neutral: np.ndarray


def sensors(path,rr,t,gap):
    at = path[rr,t-1]
    return np.column_stack((.25*at[:,0],at[:,1],at[:,2],gap))


def load(root):
    dec = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(KEY)
    frames,xs,ys,distinct,base_bits,deltas,bases = [],[],[],[],[],[],[]
    for key in dec.groups:
        day,member,code,off,p,tr = plant.load(root,key,dec)
        rr = np.arange(len(day))
        t = np.where(code,15+6*((code-1)//3),1)
        flows = p[:,rr,t,0].T
        x = sensors(p[0],rr,t,flows[:,1]-flows[:,0])
        y,bits = [],[]
        for k in range(3):
            lo,hi = tr[2*k:2*k+2,rr,t+1,0]
            base = p[k,rr,t+1,0]
            np.testing.assert_array_equal(base,np.where(base==lo,lo,hi))
            y.append(sensors(p[k],rr,t+1,hi-lo))
            bits.append((hi!=lo)&(base==hi))
        unique = np.column_stack((np.ones(len(rr),bool),flows[:,0]!=flows[:,1],
                                  (flows[:,2]!=flows[:,0])&(flows[:,2]!=flows[:,1])))
        category = np.select([~unique[:,1],unique[:,2],flows[:,2]==flows[:,0]],["single","interior","low"],default="high")
        f = pd.DataFrame(dict(day=day,member=member,category=category))
        for name,value in zip(KEY,key):
            f[name]=value
        base = np.stack([first.costs(off,end) for end in first.ENDS],axis=1)
        d = np.stack([np.stack([first.costs(path,end) for end in first.ENDS],axis=1)-base for path in tr],axis=1)
        frames.append(f)
        xs.append(x)
        ys.append(np.stack(y,axis=1))
        distinct.append(unique)
        base_bits.append(np.stack(bits,axis=1))
        deltas.append(d)
        bases.append(base)
    return Data(pd.concat(frames,ignore_index=True),*[np.concatenate(v) for v in (xs,ys,distinct,base_bits,deltas,bases)])


def candidates(data, rows, width):
    first_rules = [Rule(-1,(),(i,)) for i in range(width)]
    second_rules = [Rule(-1,(),(i,)) for i in (-1,0,1)]
    usable = data.x[rows][data.x[rows,3]>0]
    later = data.y[rows][data.unique[rows] & (data.y[rows,:,-1]>0)]
    if len(usable):
        for field,(a,b) in enumerate(np.quantile(usable,[1/3,2/3],axis=0).T):
            first_rules.extend(Rule(field,(a,b),arms) for arms in product(range(width),repeat=3) if len(set(arms))>1)
    if len(later):
        for field,c in enumerate(np.median(later,axis=0)):
            second_rules.extend(Rule(field,(c,),arms) for arms in ((0,1),(1,0)))
    return first_rules,second_rules


def last_bits(data,rows,rule):
    output = rule.apply(data.y[rows])
    return np.where(output<0,data.base_bit[rows],output)


def fit(data,rows,width):
    default = Rule(-1,(),(0,)),Rule(-1,(),(-1,))
    if data.frame.iloc[rows].day.nunique()<2:
        return default
    early,late = candidates(data,rows,width)
    p = np.stack([r.apply(data.x[rows]) for r in early])
    groups = list(data.frame.iloc[rows].groupby(KEY).indices.values())
    starts = [g[0] for g in groups]
    sizes = np.array([len(g) for g in groups])
    np.testing.assert_array_equal(np.concatenate(groups),np.arange(len(rows)))
    base = np.stack([data.neutral[rows[g],:,0].mean(axis=0) for g in groups])
    winner = None
    for j,r in enumerate(late):
        bits = last_bits(data,rows,r)
        path = 2*p+bits[np.arange(len(rows)),p]
        costs = data.delta[rows,path]
        sums = np.add.reduceat(costs,starts,axis=1)/sizes[None,:,None,None]
        sums[...,0] *= 100/base
        norm = (sums-LIMIT)/SCALE
        water_air = np.maximum(0,norm.max(axis=(1,2,3))).round(10)
        air = norm[...,0].max(axis=(1,2)).round(10)
        for i,rule in enumerate(early):
            score = (water_air[i],air[i],int(rule.field>=0)+int(r.field>=0),i,j)
            if winner is None or score<winner:
                winner,chosen = score,(rule,r)
    return chosen


def run(root,pilot):
    data = load(root)
    frame = data.frame
    dates = pd.to_datetime(frame.day)
    cutoff = pd.to_datetime(frame.day.where(frame.stage=="fit",frame.loc[frame.stage=="check","day"].min()))
    cutoff -= pd.to_timedelta(cutoff.dt.weekday,unit="D")
    records,rules,metrics,bounds = [],[],[],[]
    for date,idx in frame.groupby(cutoff).indices.items():
        train = np.flatnonzero((frame.stage=="fit") & (dates+pd.Timedelta(days=1)<date))
        rows = idx[frame.seed.to_numpy()[idx]==11] if pilot else idx
        for width in (2,3):
            early,late = fit(data,train,width)
            p = early.apply(data.x[rows])
            bits = last_bits(data,rows,late)
            out = frame.iloc[rows].copy()
            out = out.assign(row=rows,width=width,cutoff=str(date.date()),p=p,
                             low_next=bits[:,0],high_next=bits[:,1],mid_next=bits[:,2])
            records.append(out)
            rules.append(dict(width=width,cutoff=str(date.date()),days=frame.iloc[train].day.nunique(),
                              **early.record("first_"),**late.record("second_")))
    records = pd.concat(records)
    for key,g in records.groupby(KEY+["width"]):
        rows = g.row.to_numpy()
        rr = np.arange(len(rows))
        p = g.p.to_numpy()
        tail = g[["low_next","high_next","mid_next"]].to_numpy()
        ranks = 2*np.arange(3)+tail
        w = np.eye(3)[p]
        weights = {"sensor":w}
        if key[-1]==3:
            weights["matched"] = pd.DataFrame(w).groupby([g.day.to_numpy(),g.category.to_numpy()]).transform("mean").to_numpy()
        for name,weight in weights.items():
            delta = (data.delta[rows[:,None],ranks]*weight[:,:,None,None]).sum(axis=1).mean(axis=0)
            for j,end in enumerate(first.ENDS):
                saving = -100*delta[j,0]/data.neutral[rows,j,0].mean()
                half = saving>=.5-1e-9 and (delta[j,1:]<=LIMIT[1:]+1e-9).all()
                metrics.append(dict(zip(KEY+["width"],key))|dict(method=name,end=end,saving=saving,half=half)
                               |dict(zip(first.FIELDS,delta[j])))
        alt = 2*p[:,None]+np.arange(2)
        terms = data.delta[rows[:,None],alt].copy()/len(rr)
        terms[...,0] *= 100/data.neutral[rows,:,0].mean(axis=0)
        routed = ranks[rr,p]-2*p
        changed = (terms!=terms[rr,routed,None]).any(axis=(2,3))
        pick,n = first.prefix.omissions.solve(terms,changed)
        order = np.column_stack((routed,1-routed))
        check = first.verify.replacements(terms[rr[:,None],order].reshape(len(rr),2,8),
                                         np.ones_like(changed),changed[rr[:,None],order])
        assert n==check
        if pick is not None:
            assert (terms[rr,pick].sum(axis=0)<=LIMIT+1e-8).all()
        bounds.append(dict(zip(KEY+["width"],key))|dict(possible=pick is not None))
    table = pd.DataFrame(metrics)
    print(table.groupby(["width","method","stage","end"]).half.sum().unstack(["stage","end"]))
    if not pilot:
        for name,values in (("metrics",table),("rules",rules),("decisions",records.drop(columns="row")),("bounds",bounds)):
            pd.DataFrame(values).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.pilot)
