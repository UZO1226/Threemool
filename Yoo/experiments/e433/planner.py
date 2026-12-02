"""Plan four flow choices using only matured historical paired trajectories and current sensors."""
import argparse
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e432"))
import balance
sys.path.insert(0,str(HERE.parent/"e422"))
spec=importlib.util.spec_from_file_location("expanded_cohorts",HERE.parent/"e422"/"evaluate.py")
expanded=importlib.util.module_from_spec(spec)
spec.loader.exec_module(expanded)
prior,contrast,IDS=balance.prior,balance.contrast,balance.IDS
PROJECT="e433_matured_flow_planning"
METHODS=("paired","independent","frozen","carry")


def features(recent, low, high):
    water=recent[:,:,1:].astype(np.float32).astype(float)
    return np.column_stack((water[:,-1]-water[:,0],recent[:,-2:,0].sum(axis=1)*.25,
                            water[:,-1],high-low))


def observed(case,rows,slot,prefix):
    t=12+6*((case.code[rows]-1)//3)+2+slot
    recent=case.paths[prefix,rows[:,None],t[:,None]+np.arange(-3,0)]
    a=case.actions[(1<<slot)-1+prefix,rows]
    return features(recent,a[:,0],a[:,1])


@dataclass
class Node:
    days:np.ndarray
    x:np.ndarray
    options:np.ndarray
    neutral:np.ndarray


def make_bank(root,seed):
    pieces={}
    for world in prior.pi.WORLDS:
        case=expanded.load(root,seed,world)
        days=case.day.astype("datetime64[D]")
        values=contrast.physical(case.paths[IDS]).swapaxes(0,1)
        neutral=contrast.physical(case.neutral)
        for slot in range(4):
            for prefix in range(1<<slot):
                if prefix.bit_count()>=2:
                    continue
                valid=contrast.reachable(case.actions,slot,prefix) & (case.code>0)
                rows=np.flatnonzero(valid)
                data=(days[rows],observed(case,rows,slot,prefix),values[rows],neutral[rows])
                pieces.setdefault((slot,prefix),[]).append(data)
    return {key:Node(*(np.concatenate(items) for items in zip(*parts))) for key,parts in pieces.items()}


class Forecaster:
    def __init__(self, nodes, eval_days):
        self.nodes=nodes
        self.cache={}
        day=np.timedelta64(1,"D")
        self.excluded=np.unique(np.r_[eval_days-day,eval_days,eval_days+day])

    def training(self, date,slot,prefix):
        key=(date,slot,prefix)
        if key not in self.cache:
            node=self.nodes[slot,prefix]
            rows=np.flatnonzero((node.days+np.timedelta64(1,"D")<date) & ~np.isin(node.days,self.excluded))
            scale=node.x[rows].std(axis=0) if len(rows) else np.ones(node.x.shape[1])
            scale[scale<1e-8]=1.
            self.cache[key]=(rows,scale)
        return self.cache[key]

    def predict(self, date,slot,prefix,x):
        node=self.nodes[slot,prefix]
        rows,scale=self.training(date,slot,prefix)
        if not len(rows):
            return None
        order=np.argsort(np.square((node.x[rows]-x)/scale).sum(axis=1),kind="stable")
        ranked=rows[order]
        _,first=np.unique(node.days[ranked],return_index=True)
        chosen=ranked[np.sort(first)[:5]]
        assert (node.days[chosen]+np.timedelta64(1,"D")<date).all()
        assert not np.isin(node.days[chosen],self.excluded).any()
        return node.options[chosen].mean(axis=0),node.neutral[chosen].mean(axis=0),len(chosen)


def decide(predictor,date,slot,prefix,x,reference,debt,method,plan):
    bit=1<<slot
    if prefix.bit_count()>=2:
        return False,plan,0
    if method=="frozen" and slot>0:
        return bool((plan&bit) and x[-1]>0),plan,0
    outcome=predictor.predict(date,slot,prefix,x)
    if outcome is None:
        return False,prefix,0
    expected,matched,n=outcome
    use=(IDS%bit==prefix) & ((x[-1]>0) | (IDS&bit==0))
    options=IDS[use]
    baseline=reference if method=="independent" else matched
    score=balance.difference(expected[use],baseline)+debt
    selected=int(options[balance.choose(score,options)])
    return bool(selected&bit),selected,n


def archived(case,forecaster,estimated,method):
    days=case.day.astype("datetime64[D]")
    masks=np.zeros(len(days),int)
    prior_debt=np.zeros((len(days),2,4))
    counts=np.zeros((len(days),4),int)
    for member in np.unique(case.member):
        rows=np.flatnonzero(case.member==member)
        rows=rows[np.argsort(days[rows],kind="stable")]
        assert (np.diff(days[rows])>=np.timedelta64(2,"D")).all()
        debt=np.zeros((2,4))
        for r in rows:
            prior_debt[r]=debt
            plan=0
            if case.code[r]:
                for slot in range(4):
                    prefix=int(masks[r])
                    x=observed(case,np.array([r]),slot,prefix)[0]
                    high,plan,counts[r,slot]=decide(forecaster,days[r],slot,prefix,x,
                                                    estimated[r],debt,method,plan)
                    masks[r] += int(high)<<slot
            if method=="carry":
                realized=contrast.physical(case.paths[masks[r],r:r+1])[0]
                ref=estimated[r] if case.code[r] else realized
                debt=debt+balance.difference(realized,ref)
    return masks,prior_debt,counts


def live(study,stage,world,c,forecaster,method,estimated,expected,debts,counts):
    days=c.day.astype("datetime64[D]")
    mask=np.zeros(len(days),int)
    plan=np.zeros(len(days),int)
    visits=np.zeros_like(counts)
    start=np.where(c.code,12+6*((c.code-1)//3),120)
    def select(t,obs,log,base,goal,candidate,accepted):
        use=(t==start)&(candidate<base)
        rows=np.flatnonzero((start+2<=t)&(t<start+6))
        if len(rows):
            feasible=np.where(accepted,candidate,base)
            low,high=np.minimum(base,feasible),np.maximum(base,feasible)
            x=features(np.stack([step[rows] for step in log[-3:]],axis=1),low[rows],high[rows])
            for j,r in enumerate(rows):
                slot=int(t-start[r]-2)
                previous=int(mask[r])
                choice,plan[r],n=decide(forecaster,days[r],slot,previous,x[j],estimated[r],
                                        debts[r],method,int(plan[r]))
                np.testing.assert_array_equal(x[j],observed(c,np.array([r]),slot,previous)[0])
                assert n==counts[r,slot]
                mask[r] += int(choice)<<slot
                visits[r,slot]+=1
                use[r]=candidate[r]>base[r] if choice else candidate[r]<base[r]
        return use
    trace,_=prior.pi.simulate(study,world,study.dates[stage],c.code,"both",initial_pulse=False,recovery_switch=select)
    np.testing.assert_array_equal(visits,np.repeat((c.code>0)[:,None],4,axis=1))
    np.testing.assert_array_equal(mask,expected)
    np.testing.assert_array_equal(trace,c.paths[mask,np.arange(len(mask))])
    if method=="carry":
        measured=contrast.physical(trace)
        for member in np.unique(c.member):
            accumulated=np.zeros((2,4))
            group=np.flatnonzero(c.member==member)
            for r in group[np.argsort(days[group])]:
                np.testing.assert_allclose(debts[r],accumulated,rtol=0,atol=1e-9)
                ref=estimated[r] if c.code[r] else measured[r]
                accumulated+=balance.difference(measured[r],ref)
    return trace


def run(root,seed,smoke):
    nodes=make_bank(root,seed)
    historical=balance.bank(root,seed)
    study=prior.pi.HistoricalStudy(seed,root/PROJECT)
    hashes=prior.gate.hashes(study.checkpoint)
    metrics,choices=[],[]
    for stage in ("fit","check"):
        for w in prior.pi.WORLDS:
            c=prior.load(root,seed,stage,w)
            predictor=Forecaster(nodes,np.unique(c.day.astype("datetime64[D]")))
            # Inactive reference is available only once its unchanged trajectory matures.
            estimated,_,_=balance.references(c,historical,np.zeros((len(c.day),2,4)))
            for method in (("paired","carry") if smoke else METHODS):
                mask,debts,n=archived(c,predictor,estimated,method)
                trace=live(study,stage,w,c,predictor,method,estimated,mask,debts,n)
                if not smoke:
                    prior.pi.publish(study.out/f"{stage}_{w}_{method}.npz",day=c.day,member=c.member,
                                     code=c.code,mask=mask,trace=trace)
                for r in range(len(mask)):
                    choices.append(dict(seed=seed,stage=stage,world=w,method=method,day=c.day[r],member=c.member[r],
                                        active=bool(c.code[r]),mask=mask[r],**{f"n{k}":v for k,v in enumerate(n[r])}))
                ref=contrast.physical(c.neutral).mean(axis=0)
                means=contrast.physical(trace).mean(axis=0)
                for j,end in enumerate(balance.ENDS):
                    metrics.append(dict(seed=seed,stage=stage,world=w,method=method,end=end,
                                        **balance.veto.stats(means[j],ref[j])))
            if smoke:
                assert n[:,0].max()>0 and n[c.code>0,0].min()==0
                print(seed,"verified cold start, historical neighbors, live actions and delayed balance",flush=True)
                return
        print(seed,stage,"verified",flush=True)
    assert hashes==prior.gate.hashes(study.checkpoint)
    for name,records in (("metrics",metrics),("choices",choices)):
        pd.DataFrame(records).to_csv(study.out/f"{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if args.seed is not None:
        run(args.root,args.seed,args.smoke)
    else:
        for name in ("metrics","choices"):
            table=pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            table.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                table.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
