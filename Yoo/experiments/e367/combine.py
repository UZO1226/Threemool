"""Enumerate two-predicate recovery switches with paired physical constraints."""
import argparse
from dataclasses import dataclass, asdict
from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e366"))
import authority_rule as authority
s=authority.s


@dataclass(frozen=True)
class Rule:
    first: int=-1
    cut: float=0.
    low: bool=True
    second: int=-1
    cut2: float=0.
    low2: bool=True
    invert: bool=False

    def apply(self,x):
        selected=np.ones(x.shape[:-1],bool)
        if self.first>=0:
            selected &= (x[...,self.first]<=self.cut)==self.low
        if self.second>=0:
            selected &= (x[...,self.second]<=self.cut2)==self.low2
        return selected ^ self.invert


def prepare(groups):
    # Columns keep each period, plant and endpoint separate, including inactive paths in denominators.
    xs,values,limits,air=[],[],[],[]
    ng=2*len(groups)
    for g,(d,keep) in enumerate(groups):
        for w in range(2):
            active=d.active[w,keep]
            count=keep.sum()
            xs.append(d.x[w,keep][active])
            v=np.zeros((active.sum(),ng,2,4))
            v[:,2*g+w]=d.delta[w,keep][active]
            values.append(v.reshape(len(v),ng*2,4))
            limits.extend([.05*count]*2)
            air.extend(d.base[w,keep][:,:,0].sum(axis=0))
    return np.concatenate(xs),np.concatenate(values),np.array(limits),np.array(air)


def score(totals,limits,air):
    safe=(totals[...,1]<=0)&(totals[...,2]<=0)&(totals[...,3]<=limits)
    return np.where(safe.all(axis=-1),(-100*totals[...,0]/air).min(axis=-1),-np.inf)


def search(x,values,limits,air):
    total=values.sum(axis=0)
    best=0.
    rule=Rule(invert=True)
    on=score(total,limits,air)
    if on>best+1e-12:
        best,rule=float(on),Rule()
    unique=[np.unique(col,return_inverse=True) for col in x.T]
    cuts=[v[:-1]+.5*np.diff(v) for v,_ in unique]
    for j,(v,rank) in enumerate(unique):
        if len(v)<2:
            continue
        grid=np.zeros((len(v),*total.shape))
        np.add.at(grid,rank,values)
        lower=grid.cumsum(axis=0)[:-1]
        # Match e366 threshold and direction tie order.
        scores=np.stack([score(lower,limits,air),score(total-lower,limits,air)],axis=-1)
        i,side=np.unravel_index(np.argmax(scores),scores.shape)
        if scores[i,side]>best+1e-12:
            best,rule=scores[i,side],Rule(j,cuts[j][i],side==0)
    stump=best
    for j,k in combinations(range(len(unique)),2):
        a,b=cuts[j],cuts[k]
        if not len(a) or not len(b):
            continue
        grid=np.zeros((len(a)+1,len(b)+1,*total.shape))
        np.add.at(grid,(unique[j][1],unique[k][1]),values)
        sums=grid.cumsum(axis=0).cumsum(axis=1)
        lower=sums[:-1,:-1]
        left=sums[:-1,-1:]
        bottom=sums[-1:,:-1]
        for low,low2 in product((True,False),repeat=2):
            if low and low2:
                section=lower
            elif low:
                section=left-lower
            elif low2:
                section=bottom-lower
            else:
                section=total-left-bottom+lower
            for reverse in (False,True):
                scores=score(total-section if reverse else section,limits,air)
                i,l=np.unravel_index(np.argmax(scores),scores.shape)
                if scores[i,l]>best+1e-12:
                    best=scores[i,l]
                    rule=Rule(j,a[i],low,k,b[l],low2,reverse)
    actual=score(values[rule.apply(x)].sum(axis=0),limits,air)
    np.testing.assert_allclose(actual,best,rtol=0,atol=1e-9)
    return rule,best,stump


def probe():
    rng=np.random.default_rng(367)
    for _ in range(4):
        x=rng.integers(0,4,(18,3))
        values=rng.integers(-4,6,(18,2,4)).astype(float)
        limits=np.array([.9,.9])
        air=np.array([80.,95.])
        _,attained,_=search(x,values,limits,air)
        candidates=[Rule(),Rule(invert=True)]
        for j in range(3):
            for cut in np.unique(x[:,j])[:-1]:
                for low in (True,False):
                    candidates.append(Rule(j,cut,low))
                    for k in range(j+1,3):
                        for cut2 in np.unique(x[:,k])[:-1]:
                            for low2,rev in product((True,False),repeat=2):
                                candidates.append(Rule(j,cut,low,k,cut2,low2,rev))
        exact=max(score(values[r.apply(x)].sum(axis=0),limits,air) for r in candidates)
        np.testing.assert_allclose(attained,exact,rtol=0,atol=1e-10)


def run(root):
    probe()
    metrics,rules,choices,upper=[],[],[],[]
    old=pd.read_csv(authority.HERE/"rules.csv").set_index(["seed","stage","fold"])
    old_upper=pd.read_csv(authority.HERE/"hindsight.csv").query("features==8").set_index("seed")
    for seed in range(10,15):
        train,check=[authority.load(root,seed,stage) for stage in ("fit","check")]
        weeks=pd.DatetimeIndex(train.day).to_period("W").astype(str).to_numpy()
        assert len(set(weeks))==12 and max(train.day)<min(check.day)
        for stage,data in (("fit",train),("check",check)):
            picks=np.zeros_like(data.active)
            covered=np.zeros(len(data.day),int)
            for fold in sorted(set(weeks)) if stage=="fit" else ["all"]:
                fitting=weeks!=fold
                target=~fitting if stage=="fit" else np.ones(len(data.day),bool)
                assert set(train.day[fitting]).isdisjoint(data.day[target])
                policy,best,stump=search(*prepare([(train,fitting)]))
                np.testing.assert_allclose(stump,old.loc[(seed,stage,fold),"train_worst_pct"],rtol=0,atol=1e-9)
                picks[:,target]=data.active[:,target] & policy.apply(data.x[:,target])
                covered[target]+=1
                rules.append(dict(seed=seed,stage=stage,fold=fold,**asdict(policy),score=best,stump=stump))
            np.testing.assert_array_equal(covered,1)
            s.evaluate(data,picks,seed,stage,metrics)
            for w,world in enumerate(s.WORLDS):
                choices.extend(dict(seed=seed,stage=stage,world=world,day=day,member=i%5,
                                    on=bool(picks[w,i])) for i,day in enumerate(data.day))
        policy,best,stump=search(*prepare([(d,np.ones(len(d.day),bool)) for d in (train,check)]))
        np.testing.assert_allclose(stump,old_upper.loc[seed,"worst_pct"],rtol=0,atol=1e-9)
        upper.append(dict(seed=seed,**asdict(policy),score=best,stump=stump,half=best>=.5))
        print(seed,"verified",best,flush=True)
    m=pd.DataFrame(metrics)
    seeds=m.groupby(["seed","stage","arm"])[["positive","half"]].all()
    for file,rows in (("metrics",m),("rules",rules),("decisions",choices),("hindsight",upper)):
        pd.DataFrame(rows).to_csv(HERE/(file+".csv"),index=False)
    seeds.to_csv(HERE/"by_seed.csv")
    print(seeds.groupby(["seed","arm"]).half.all().groupby("arm").sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
