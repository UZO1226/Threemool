"""Learn and operate a first crossing on either or both ninety-minute start grids."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import fcntl
import sys
import numpy as np
import pandas as pd

from grid_data import EXP, HistoricalStudy, PROJECT, STEPS, WORLDS, publish, rollout
sys.path.insert(0,str(EXP/"e302"))
from load_rule import Rule, signal, train
from run_load import (archived_inflow, eligible_days, encode_rule, historical_gate, load_history, save_complete,
                      summarize)
from verify_physical import physical
from profiles import PROFILES, water_and_air

GRIDS=(tuple(range(0,14,2)),tuple(range(1,14,2)),tuple(range(14)))
METHODS=("interleaved","coarse","shifted","phase")
STAGES=("fit","check","early","late")


@dataclass(frozen=True)
class Plan:
    grid: int
    rule: Rule

    def at(self, slot, value):
        times=GRIDS[self.grid]
        if slot not in times:
            return 0
        local=self.rule.at(times.index(slot),value)
        return 3*slot+(local-1)%3+1 if local else 0

    def encode(self):
        row=encode_rule(self.rule)
        return [self.grid,*row,*([0.]*(18-len(row)))]


def inputs(study,dates):
    return np.array([[archived_inflow(study.days[d],step)[[0,2]] for step in STEPS] for d in dates])


def join_history(root,seed):
    history=load_history(root,seed)
    dates=history["day"]
    fine=np.zeros((2,len(dates),43,4))
    coarse_columns = [3*t+p for t in GRIDS[0] for p in (1,2,3)]
    shifted_columns = [3*t+p for t in GRIDS[1] for p in (1,2,3)]
    fine[:,:,coarse_columns] = history["cost"][:,:,1:]
    for w,world in enumerate(WORLDS):
        folder=root/PROJECT/f"s{seed}"/"training"/world
        for i,d in enumerate(dates):
            with np.load(folder/f"{d}.npz") as f:
                assert f["day"].item()==d
                np.testing.assert_array_equal(f["member"],np.arange(5))
                np.testing.assert_allclose(f["volume"].mean(),history["volume"][w,i],atol=1e-9,rtol=0)
                fine[w,i,shifted_columns] = f["outcomes"].mean(axis=0)[1:]
    return dates,fine,history["volume"]


def replay(plans,windows):
    loads=signal(windows,"load")
    return np.array([next((code for slot,v in enumerate(row) if (code:=p.at(slot,v))),0)
                     for p,row in zip(plans,loads,strict=True)])


def fit(inputs_,cost,volume):
    plans,scores=[],[]
    for grid,times in enumerate(GRIDS):
        columns=[0]+[3*t+p for t in times for p in (1,2,3)]
        rule=train(inputs_[:,times,:],cost[:,:,columns,:],volume,"load")
        plan=Plan(grid,rule)
        ids=replay([plan]*len(inputs_),inputs_)
        totals=cost[:,np.arange(len(ids)),ids].sum(axis=1)
        assert (totals[:,1:]<=len(ids)*np.array([0,0,.05])+1e-10).all()
        scores.append((100*totals[:,0]/volume.sum(axis=1)).min())
        plans.append(plan)
    return dict(interleaved=plans[int(np.argmax(scores))],coarse=plans[0],shifted=plans[1],
                phase=plans[int(np.argmax(scores[:2]))])


class Selector:
    def __init__(self,plans):
        self.plans=plans
        self.used=np.zeros(len(plans),bool)

    def __call__(self,slot,sensors):
        loads=signal(sensors,"load")
        orders=np.zeros(len(loads),int)
        for i in np.flatnonzero(~self.used):
            orders[i]=self.plans[i].at(slot,loads[i])
        self.used|=orders>0
        return orders


def verify_delivery(trace,baseline,codes):
    expected=np.full((len(codes),95),1000)
    for i,code in enumerate(codes):
        if code:
            start=6*((code-1)//3)
            expected[i,start:start+12]=np.repeat(PROFILES[(code-1)%3+1],6)
    np.testing.assert_array_equal(trace["scale"],np.repeat(expected,5,axis=0))
    for key in ("day","member"):
        np.testing.assert_array_equal(trace[key],baseline[key])
    def outcomes(archive):
        return water_and_air(np.stack([archive[k] for k in ("air","nh4","max_do")],axis=2))
    delta=outcomes(trace)-outcomes(baseline)
    delta[:,0]*=-1
    return delta.reshape(len(codes),5,4).mean(axis=1)


def operate(root,seed,stage):
    if stage in ("early","late") and not historical_gate(root,PROJECT,"interleaved"):
        raise ValueError("historical gate failed")
    study=HistoricalStudy(seed,root/PROJECT)
    with (study.out/".operate.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        train_days,cost,volume=join_history(root,seed)
        x=inputs(study,train_days)
        dates=np.asarray(study.dates[stage])
        current=inputs(study,dates)
        sets,groups=np.unique(eligible_days(dates,train_days,stage),axis=0,return_inverse=True)
        plans={m:[None]*len(dates) for m in METHODS}
        for i,mask in enumerate(sets):
            selected=fit(x[mask],cost[:,mask],volume[:,mask])
            for m,p in selected.items():
                for j in np.flatnonzero(groups==i):
                    plans[m][j]=p
        encoded={m:np.array([p.encode() for p in plans[m]]) for m in METHODS}
        rulespath=study.out/f"rules_{stage}.npz"
        if not rulespath.exists():
            publish(rulespath,day=dates,training_days=train_days,**encoded)
        with np.load(rulespath) as saved:
            for key,v in dict(encoded,day=dates,training_days=train_days).items():
                np.testing.assert_array_equal(saved[key],v)
        historical=stage in ("fit","check")
        if stage=="fit":
            day_index=pd.Index(train_days).get_indexer(dates)
            assert (day_index>=0).all()
        if historical:
            old=root/"e302_load_crossing"/f"s{seed}"
            with np.load(old/f"rules_{stage}.npz") as f:
                np.testing.assert_array_equal(encoded["coarse"][:,1:12],f["load"])
        rows=[]
        for w,world in enumerate(WORLDS):
            folder=study.out/stage/world
            folder.mkdir(parents=True,exist_ok=True)
            basefile=root/"e281_flow_memory"/f"s{seed}"/stage/world/"baseline.npz"
            _,base=physical(basefile,stage)
            with np.load(basefile) as reference:
                baseline={k:reference[k] for k in ("day","member","air","nh4","max_do")}
            for m in METHODS:
                path=folder/(m+".npz")
                if not path.exists():
                    trace=rollout(study,world,dates,Selector(plans[m]))
                    publish(path,**trace)
                ids=replay(plans[m],current)
                with np.load(path) as trace:
                    np.testing.assert_array_equal(trace["readings"],current)
                    np.testing.assert_array_equal(trace["code"],np.repeat(ids,5))
                    measured=verify_delivery(trace,baseline,ids)
                    if stage=="fit":
                        np.testing.assert_allclose(measured,cost[w,day_index,ids],rtol=0,atol=1e-9)
                    if historical and m=="coarse":
                        with np.load(old/stage/world/"load.npz") as orig:
                            for key in ("day","member","scale","nh4","max_do","air"):
                                np.testing.assert_array_equal(trace[key],orig[key])
                _,actual=physical(path,stage)
                delta=actual-base
                pct=100*(1-actual[0]/base[0])
                safe=(delta[1:]<=[0,0,.05]).all()
                rows.append(dict(seed=seed,stage=stage,world=world,method=m,air=delta[0],
                                 nh=delta[1],do=delta[2],mean_nh4=delta[3],saving_pct=pct,
                                 basic=bool(safe and pct>0),strong=bool(safe and (pct>0 if historical else pct>=.5))))
        save_complete(pd.DataFrame(rows),study.out/f"metrics_{stage}.csv")


def probe():
    p=Plan(1,Rule(-1,0,True,2,(2.,)*7))
    windows=np.zeros((1,14,2))
    windows[:,:,1]=1
    windows[0,2,0]=3
    windows[0,3,0]=4
    assert replay([p],windows).item()==11
    selector=Selector([p])
    actual=[selector(i,windows[:,i])[0] for i in range(14)]
    assert actual==[0,0,0,11]+[0]*10
    rng=np.random.default_rng(324)
    x=rng.normal(size=(18,14,2))
    cost=np.zeros((2,18,43,4))
    cost[:,:,42,0]=1
    plans=fit(x,cost,np.ones((2,18)))
    assert replay([plans["interleaved"]]*18,x).tolist()==[42]*18
    assert replay([plans["coarse"]]*18,x).tolist()==[0]*18


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("action",choices=["operate","historical","all"])
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--stage",choices=STAGES)
    args=p.parse_args()
    probe()
    if args.action=="operate":
        if args.seed is None or args.stage is None:
            p.error("operate needs stage and seed")
        operate(args.root,args.seed,args.stage)
    else:
        stages=("fit","check") if args.action=="historical" else STAGES
        metrics,verdict=summarize(args.root,stages,project=PROJECT,methods=METHODS)
        for name,table in (("metrics",metrics),("verdict",verdict)):
            save_complete(table,args.root/PROJECT/f"{args.action}_{name}.csv")
        print(verdict.to_string(index=False))
