"""Cross-fit an observable switch for bounded ammonia feedback after a neutral prefix."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e330"))
from verify_bound import physical

WORLDS=("raw","refit")
FEATURES=("nh4","max_do","nh4_change","do_change","delivered_m3")
MEASURES=("air","nh","do","mean_nh4")
ENDS=(95,120)


@dataclass
class Data:
    day: np.ndarray
    active: np.ndarray
    x: np.ndarray
    paths: np.ndarray
    base: np.ndarray
    delta: np.ndarray


def load(root,seed,stage):
    features,active,paths=[],[],[]
    for world in WORLDS:
        cell=Path(f"s{seed}")/stage/world
        folder=root/"e325_overnight"/cell
        with np.load(folder/"neutral.npz") as n, np.load(root/"e363_recovery_only"/cell/"recovery.npz") as r:
            days,member,code=(r[k] for k in ("day","member","code"))
            np.testing.assert_array_equal(member,n["member"])
            np.testing.assert_array_equal(days,n["day"])
            if paths:
                np.testing.assert_array_equal(day,days)
            day=days
            off=np.stack([n[k] for k in ("air","nh4","max_do")],axis=-1)
            on=r["trace"]
        enabled=code>0
        end=np.where(enabled,6*((code-1)//3)+12,120)
        prefix=np.arange(120)<end[:,None]
        np.testing.assert_array_equal(on[prefix],off[prefix])
        rows=np.arange(len(day))
        window=off[rows[:,None],end[:,None]+np.arange(-6,0)]
        current=off[rows,end-1,1:].astype(np.float32).astype(float)
        before=off[rows,end-7,1:].astype(np.float32).astype(float)
        features.append(np.column_stack((current,current-before,window[:,:,0].sum(axis=1)*.25)))
        active.append(enabled)
        paths.append((off,on))
    paths=np.array(paths)
    costs=np.array([[[physical(trace,end) for end in ENDS] for trace in pair] for pair in paths])
    # World, path, horizon, physical measure
    base=costs[:,0].transpose(0,2,1,3)
    delta=(costs[:,1]-costs[:,0]).transpose(0,2,1,3)
    return Data(day,np.array(active),np.array(features),paths,base,delta)


def switches(rule,x,active):
    j,value,low=rule
    if j<0:
        return active.copy() if low else np.zeros_like(active)
    return active & ((x[:,:,j]<=value)==low)


def rules(x,active):
    yield -1,0.,False
    yield -1,0.,True
    for j in range(x.shape[-1]):
        values=np.unique(x[:,:,j][active])
        for left,right in zip(values[:-1],values[1:]):
            midpoint=left+(right-left)*.5
            yield j,midpoint,True
            yield j,midpoint,False


def fit(data,train):
    x=data.x[:,train]
    active=data.active[:,train]
    delta=data.delta[:,train]
    base_air=data.base[:,train][:,:,:,0].mean(axis=1)
    best=-np.inf
    for rule in rules(x,active):
        use=switches(rule,x,active)
        diff=(delta*use[:,:,None,None]).mean(axis=1)
        if (diff[:,:,1:]>[0,0,.05]).any():
            continue
        worst=(-100*diff[:,:,0]/base_air).min()
        if worst>best+1e-12:
            best=worst
            selected=rule
    assert np.isfinite(best)
    return selected,best


def evaluate(data,picks,seed,stage,rows):
    for w,world in enumerate(WORLDS):
        enabled=data.active[w]
        used=picks[w]
        assert not (used&~enabled).any()
        rate=used.sum()/max(enabled.sum(),1)
        arms={"rule":used,"off":np.zeros_like(used),"on":enabled,"matched":rate*enabled}
        for arm,weight in arms.items():
            if arm=="matched":
                np.testing.assert_allclose(weight.sum(),used.sum(),rtol=0,atol=1e-10)
            for h,end in enumerate(ENDS):
                diff=(data.delta[w,:,h]*weight[:,None]).mean(axis=0)
                base=data.base[w,:,h].mean(axis=0)
                if arm!="matched":
                    chosen=data.paths[w,weight.astype(int),np.arange(len(used))]
                    np.testing.assert_allclose(physical(chosen,end).mean(axis=0)-base,diff,rtol=0,atol=1e-8)
                saving=-100*diff[0]/base[0]
                safe=(diff[1:]<=[0,0,.05]).all()
                rows.append(dict(seed=seed,stage=stage,world=world,arm=arm,end=end,on=weight.sum(),
                                 **dict(zip(MEASURES,diff)),saving_pct=saving,safe=safe,
                                 positive=safe and saving>0,half=safe and saving>=.5))


def run(root, *, loader=load, features=FEATURES, output=HERE):
    metrics,choices,decisions=[],[],[]
    for seed in range(10,15):
        train=loader(root,seed,"fit")
        check=loader(root,seed,"check")
        weeks=pd.DatetimeIndex(train.day).to_period("W").astype(str).to_numpy()
        assert len(set(weeks))==len(set(train.day))==12
        assert max(train.day)<min(check.day)
        assert not set(weeks).intersection(pd.DatetimeIndex(check.day).to_period("W").astype(str))
        for stage,data in (("fit",train),("check",check)):
            assigned=np.zeros(len(data.day),int)
            picks=np.zeros_like(data.active)
            for fold in sorted(set(weeks)) if stage=="fit" else ["all"]:
                fitting=weeks!=fold
                target=~fitting if stage=="fit" else np.ones(len(data.day),bool)
                assert set(train.day[fitting]).isdisjoint(data.day[target])
                rule,score=fit(train,fitting)
                picks[:,target]=switches(rule,data.x[:,target],data.active[:,target])
                assigned[target]+=1
                j,threshold,low=rule
                choices.append(dict(seed=seed,stage=stage,fold=fold,feature=features[j] if j>=0 else "constant",
                                    threshold=threshold,low_on=low,train_worst_pct=score,
                                    train_dates=" ".join(np.unique(train.day[fitting]))))
            np.testing.assert_array_equal(assigned,np.ones(len(data.day),int))
            evaluate(data,picks,seed,stage,metrics)
            for w,world in enumerate(WORLDS):
                for i,(day,on) in enumerate(zip(data.day,picks[w])):
                    decisions.append(dict(seed=seed,stage=stage,world=world,day=day,member=i%5,
                                          active=data.active[w,i],on=on))
    m=pd.DataFrame(metrics)
    old=pd.read_csv(HERE.parent/"e363/metrics.csv").query("arm=='recovery'").copy()
    old["end"]=old.horizon.map({"day":95,"total":120})
    ref=m.query("arm=='on'").merge(old,on=["seed","stage","world","end"],validate="one_to_one")
    assert len(ref)==40
    for k in (*MEASURES,"saving_pct","half"):
        np.testing.assert_allclose(ref[k+"_x"],ref[k+"_y"],atol=1e-8,rtol=0)
    seeds=m.groupby(["seed","stage","arm"])[["positive","half"]].all()
    m.to_csv(output/"metrics.csv",index=False)
    seeds.to_csv(output/"by_seed.csv")
    pd.DataFrame(choices).to_csv(output/"rules.csv",index=False)
    pd.DataFrame(decisions).to_csv(output/"decisions.csv",index=False)
    print(seeds.groupby(["seed","arm"]).half.all().groupby("arm").sum())
    print(m.groupby(["arm","end"])[["positive","half"]].sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
