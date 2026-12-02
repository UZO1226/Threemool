"""Use causal influent ammonium measurements in the two-stage recovery policy."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e371"))
import sequential as seq

MODES=("air_per_kg","load_kg")
RAW=Path("/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process")


class Influent:
    def __init__(self,root,raw):
        checks=json.loads((root/"e30/prepared/data_manifest.json").read_text())["raw_sha256"]
        online=raw/"train_val_test_online_dataset.csv"
        dynamic=raw/"train_val_test_dynamic_influent.csv"
        for path in (online,dynamic):
            assert hashlib.sha256(path.read_bytes()).hexdigest()==checks[path.name]
        self.flow=pd.read_csv(online,sep="\t",usecols=["DATETIME","Q_inf"],parse_dates=["DATETIME"]).set_index("DATETIME").Q_inf
        self.readings=pd.read_csv(dynamic,sep="\t",skiprows=[1],usecols=["Time","S_NH"])
        assert np.all(np.diff(self.readings.Time)>0) and np.all(self.readings.S_NH>0)
        assert (np.diff(self.flow.index)==np.timedelta64(15,"m")).all()
        self.dt=np.arange(len(self.flow),dtype=float)*15/1440
        pos=np.searchsorted(self.readings.Time,self.dt,side="right")-1
        assert pos.min()>=0 and (self.readings.Time.to_numpy()[pos]<=self.dt).all()
        self.times=self.readings.Time.to_numpy()[pos]
        self.mass=self.flow.to_numpy()*self.readings.S_NH.to_numpy()[pos]*.25/1000
        self.prepared=pd.read_pickle(root/"e139/main/prefix108/prepared/data.pkl")["data"].q_in

    def window(self,day,end):
        starts=pd.DatetimeIndex(day)+pd.Timedelta(minutes=12)
        first=self.flow.index.get_indexer(starts)
        assert (first>=0).all()
        steps=first[:,None]+end[:,None]+np.arange(-6,0)
        dates=self.flow.index.to_numpy()[steps]
        assert (dates[:,-1]<self.flow.index.to_numpy()[first+end]).all()
        np.testing.assert_allclose(self.prepared.loc[dates.ravel()].to_numpy().reshape(steps.shape),
                                   self.flow.to_numpy()[steps],atol=1e-9,rtol=0)
        ix=np.searchsorted(self.readings.Time,self.dt[steps],side="right")-1
        assert (self.readings.Time.to_numpy()[ix+1]>self.dt[steps]).all()
        mass=self.mass[steps].sum(axis=1)
        assert np.isfinite(mass).all() and (mass>0).all()
        return mass


def extend(root,seed,stage,base,inflow,mode):
    pre=np.zeros(base.base.active.shape)
    post=np.zeros_like(pre)
    for w,world in enumerate(seq.s.WORLDS):
        with np.load(root/"e369_timed_recovery"/f"s{seed}"/stage/world/"timed.npz") as f:
            codes=f["code"]
            day=f["day"]
        idx=np.flatnonzero(codes)
        start=6*((codes[idx]-1)//3)+12
        before=inflow.window(day[idx],start)
        after=inflow.window(day[idx],start+6)
        if mode=="air_per_kg":
            before=base.base.x[w,idx,4]/before
            after=base.reaction[w,idx,4]/after
        pre[w,idx]=before
        post[w,idx]=after
    data=replace(base.base,x=np.concatenate((base.base.x,pre[:,:,None]),axis=2))
    return replace(base,base=data,reaction=np.concatenate((base.reaction,post[:,:,None]),axis=2))


def old_rule(row):
    policy=[]
    for name,variables in (("start",seq.authority.FEATURES),("continue",seq.REACTIONS)):
        feature=row[name+"_variable"]
        j=-1 if feature=="constant" else variables.index(feature)
        policy.append((j,row[name+"_cut"],row[name+"_low"]))
    return tuple(policy)


def fit(cases,baseline):
    policy=old_rule(baseline)
    best=baseline.worst_pct
    # The incumbent contains all old/old pairs. Cover new/all and all/new.
    for options in (dict(start_features=[8]),dict(continue_features=[6])):
        r,v,_=seq.search(cases,**options)
        if v>best+1e-12:
            policy,best=r,v
    return policy,best


def record(seed,stage,fold,mode,policy,score):
    row=dict(seed=seed,stage=stage,fold=fold,method=mode,worst_pct=score)
    for name,names,(j,cut,low) in zip(("start","continue"),(seq.authority.FEATURES,seq.REACTIONS),policy):
        row.update({name+"_variable":((*names,mode)[j] if j>=0 else "constant"),
                    name+"_cut":cut,name+"_low":low})
    return row


def run(root,raw):
    inflow=Influent(root,raw)
    old=pd.read_csv(seq.HERE/"rules.csv",float_precision="round_trip").set_index(["seed","stage","fold"])
    old_h=pd.read_csv(seq.HERE/"hindsight.csv",float_precision="round_trip").set_index("seed")
    metrics,rules,decisions,upper=[],[],[],[]
    for seed in range(10,15):
        datasets={stage:seq.load(root,seed,stage) for stage in ("fit","check")}
        for mode in MODES:
            train,check=[extend(root,seed,stage,datasets[stage],inflow,mode) for stage in ("fit","check")]
            weeks=pd.DatetimeIndex(train.base.day).to_period("W").astype(str).to_numpy()
            for stage,item in (("fit",train),("check",check)):
                act=np.full(item.base.active.shape,-1,int)
                for fold in sorted(set(weeks)) if stage=="fit" else ["all"]:
                    keep=weeks!=fold
                    target=~keep if stage=="fit" else np.ones(len(item.base.day),bool)
                    assert set(train.base.day[keep]).isdisjoint(item.base.day[target])
                    rule,best=fit([(train,keep)],old.loc[(seed,stage,fold)])
                    act[:,target]=seq.actions(item,target,rule)
                    rules.append(record(seed,stage,fold,mode,rule,best))
                assert (act>=0).all()
                batch=[]
                seq.evaluate(item,act,seed,stage,batch)
                metrics.extend(dict(**r,method=mode) for r in batch)
                for w,world in enumerate(seq.s.WORLDS):
                    decisions.extend(dict(seed=seed,stage=stage,world=world,day=d,member=i%5,method=mode,
                                          action=int(act[w,i])) for i,d in enumerate(item.base.day))
            cases=[(it,np.ones(len(it.base.day),bool)) for it in (train,check)]
            policy,best=fit(cases,old_h.loc[seed])
            upper.append(record(seed,"pooled","all",mode,policy,best))
            print(seed,mode,"verified",best,flush=True)
    metrics=pd.DataFrame(metrics)
    for name,rows in (("metrics",metrics),("rules",rules),("decisions",decisions),("hindsight",upper)):
        pd.DataFrame(rows).to_csv(HERE/(name+".csv"),index=False)
    seeds=metrics.groupby(["method","arm","seed","stage"])[["positive","half"]].all()
    seeds.to_csv(HERE/"by_seed.csv")
    print(seeds.groupby(["method","arm","seed"]).half.all().groupby(["method","arm"]).sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--raw",type=Path,default=RAW)
    args=parser.parse_args()
    run(args.root,args.raw)
