"""Directly fit the two decisions on the state reached by each candidate first rule."""
import argparse
from dataclasses import asdict,dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e408"))
import policy as prior

model=prior.model
capacity=prior.capacity
PROJECT="e411_joint_trees"
METHODS=("feedback","plan")


@dataclass(frozen=True)
class Front:
    feature: int=-1
    cut: float=0.
    above: bool=False

    def predict(self,x):
        if self.feature<0:
            return np.full(len(x),int(self.above))
        return ((x[:,self.feature]>self.cut)==self.above).astype(int)


def fronts(x):
    yield Front()
    yield Front(above=True)
    for j in range(4):
        bounds=np.unique(np.quantile(x[:,j],[.25,.5,.75])) if j<3 else [0.]
        for v in bounds:
            side=x[:,j]>v
            if side.any() and not side.all():
                for above in (False,True):
                    yield Front(j,float(v),above)


@dataclass
class Cases:
    day: np.ndarray
    member: np.ndarray
    code: np.ndarray
    initial: np.ndarray
    final: np.ndarray
    paths: np.ndarray
    neutral: np.ndarray


def load(root,seed,stage,world):
    day,member,code,neutral,commands=prior.stages.load_choices(root,seed,stage,world)
    paths=np.stack([commands["off"],commands["both"]])
    final=np.stack([prior.signals(p[0],code)["response"] for p in paths])
    ix=np.flatnonzero(code)
    t=6*((code[ix]-1)//3)+12
    with np.load(root/model.PROJECT/f"s{seed}"/(stage+"_"+world+".npz")) as f:
        delta=f["delta"]
        np.testing.assert_array_equal(code,f["code"])
    before=paths[0,0,ix,t-1,1:].astype(np.float32).astype(float)
    now=paths[0,0,ix,t,1:].astype(np.float32).astype(float)
    initial=np.zeros((len(code),4))
    initial[ix]=np.column_stack((now-before,.25*paths[0,0,ix,t,0],np.sign(delta[ix])))
    return Cases(day,member,code,initial,final,paths,neutral)


def training(cases,mask):
    first,second,cost=[],[],[]
    for w,c in enumerate(cases.values()):
        on=c.code[mask]>0
        first.append(c.initial[mask][on])
        second.append(c.final[:,mask][:,on])
        tensors=np.stack([capacity.contributions(p[:,mask],c.neutral[mask]) for p in c.paths])
        val=np.zeros((2,on.sum(),3,4,4))
        val[:,:,:,2*w:2*w+2]=tensors[:,on]
        assert not tensors[:,~on].any()
        cost.append(val)
    return np.concatenate(first),np.concatenate(second,axis=1),np.concatenate(cost,axis=1)


def fit(inputs,method):
    x,later,cost=inputs
    index=np.arange(len(x))
    best=-np.inf
    chosen=(Front(),prior.tree.Tree((0,)))
    fixed=None
    for first in fronts(x):
        take=first.predict(x)
        actual=later[take,index] if method=="feedback" else x[:,:3]
        second,value=prior.tree.fit(actual,cost[take,index])
        if fixed is None:
            fixed=value
        if value>best+1e-10:
            best=value
            chosen=(first,second)
    assert best>=fixed-1e-8
    return chosen,best,fixed


def replay(study,stage,world,c,method,rules,expected):
    start=np.where(c.code,6*((c.code-1)//3)+12,120)
    n=len(c.code)
    initial=np.zeros((n,2))
    early=np.zeros((n,4))
    first=np.zeros(n,int)
    suffix=np.zeros(n,int)
    visits=np.zeros((n,3),int)
    def switch(t,obs,log,base,goal,candidate,accepted):
        init=np.flatnonzero(t==start)
        if len(init):
            initial[init]=np.column_stack((obs[init,0],obs[init,2:5].max(1)))
            visits[init,0]+=1
        ix=np.flatnonzero(t==start+1)
        if len(ix):
            now=np.column_stack((obs[ix,0],obs[ix,2:5].max(1))).astype(float)
            sign=np.sign(np.where(accepted[ix],candidate[ix]-base[ix],0.))
            early[ix]=np.column_stack((now-initial[ix],.25*log[-1][ix,0],sign))
            np.testing.assert_array_equal(early[ix],c.initial[ix])
            for i in ix:
                first[i]=rules[i][0].predict(early[i:i+1])[0]
            visits[ix,1]+=1
        ix=np.flatnonzero(t==start+2)
        if len(ix):
            now=np.column_stack((obs[ix,0],obs[ix,2:5].max(1))).astype(float)
            final=np.column_stack((now-initial[ix],.25*(log[-2][ix,0]+log[-1][ix,0])))
            np.testing.assert_array_equal(final,c.final[first[ix],ix])
            features=final if method=="feedback" else early[ix,:3]
            for i,row in zip(ix,features):
                suffix[i]=rules[i][1].predict(row[None])[0]
            visits[ix,2]+=1
        mode=np.where(t==start,1,np.where(t==start+1,3*first,model.mag.IDS[suffix]))
        take=(((mode&1)>0)&(candidate<base))|(((mode&2)>0)&(candidate>base))
        return (t>=start)&(t<start+6)&take
    trace,_=model.pi.simulate(study,world,study.dates[stage],c.code,"both",initial_pulse=False,recovery_switch=switch)
    np.testing.assert_array_equal(visits,np.repeat((c.code>0)[:,None],3,axis=1))
    np.testing.assert_array_equal(np.stack((first,suffix)),expected)
    np.testing.assert_array_equal(trace,c.paths[first,suffix,np.arange(n)])
    return trace


def run(root,seed):
    study=model.pi.HistoricalStudy(seed,root/PROJECT)
    train={w:load(root,seed,"fit",w) for w in model.pi.WORLDS}
    prev=pd.read_csv(prior.HERE/"rules.csv").query("seed==@seed and method=='response'").set_index(["stage","fold"])
    records,metrics,decisions=[],[],[]
    for stage in ("fit","check"):
        cases=train if stage=="fit" else {w:load(root,seed,stage,w) for w in model.pi.WORLDS}
        days=cases["raw"].day
        weeks=pd.DatetimeIndex(days).to_period("W").astype(str).to_numpy()
        policies={m:[None]*len(days) for m in METHODS}
        for fold in sorted(set(weeks)) if stage=="fit" else ["all"]:
            target=weeks==fold if stage=="fit" else np.ones(len(days),bool)
            mask=prior.eligible(train["raw"].day,days[target],stage=="fit")
            inp=training(train,mask)
            for m in METHODS:
                rules,value,fixed=fit(inp,m)
                if m=="feedback":
                    baseline=prev.loc[stage,fold].optimum
                    if pd.isna(baseline):
                        assert not np.isfinite(fixed)
                    else:
                        np.testing.assert_allclose(fixed,baseline,atol=1e-8,rtol=0)
                for i in np.flatnonzero(target):
                    policies[m][i]=rules
                records.append(dict(seed=seed,stage=stage,fold=fold,method=m,days=len(set(train["raw"].day[mask])),
                                    optimum=value if np.isfinite(value) else None,
                                    front=json.dumps(asdict(rules[0])),suffix=json.dumps(asdict(rules[1]))))
        for m,rules in policies.items():
            for world,c in cases.items():
                n=len(c.code)
                on=c.code>0
                first=np.array([a.predict(row[None])[0] if b else 0 for (a,_),row,b in zip(rules,c.initial,on)])
                final=c.final[first,np.arange(n)] if m=="feedback" else c.initial[:,:3]
                suffix=np.array([s.predict(row[None])[0] if b else 0 for (_,s),row,b in zip(rules,final,on)])
                trace=replay(study,stage,world,c,m,rules,(first,suffix))
                model.pi.publish(study.out/(stage+"_"+world+"_"+m+".npz"),day=c.day,member=c.member,code=c.code,
                                 front=first,suffix=suffix,trace=trace)
                decisions.extend(dict(seed=seed,stage=stage,world=world,method=m,day=d,member=k,active=b,
                                      command=("off","both")[a],suffix=model.mag.MENU[s]) for d,k,b,a,s in
                                 zip(c.day,c.member,on,first,suffix))
                freq=np.bincount(3*first[on]+suffix[on],minlength=6)/on.sum()
                for end in capacity.ENDS:
                    v=capacity.report.physical(c.paths,end).reshape(6,n,4)
                    base=capacity.report.physical(c.neutral,end).mean(0)
                    random=(freq@v[:,on].sum(1)+v[0,~on].sum(0))/n
                    means={m:capacity.report.physical(trace,end).mean(0),m+"_random":random}
                    if m=="feedback":
                        means["off_then_cut"]=v[0].mean(0)
                    for name,physical in means.items():
                        d=physical-base
                        pct=-100*d[0]/base[0]
                        safe=(d[1:]<=capacity.LIMIT[1:]+1e-9).all()
                        metrics.append(dict(seed=seed,stage=stage,world=world,method=name,end=end,saving_pct=pct,safe=safe,
                                            half=safe and pct>=.5,**dict(zip(capacity.report.MEASURES,d))))
    for name,rows in (("metrics",metrics),("rules",records),("decisions",decisions)):
        pd.DataFrame(rows).to_csv(study.out/(name+".csv"),index=False)
    print(seed,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    arg=p.parse_args()
    if arg.seed is None:
        for name in ("metrics","rules","decisions"):
            df=pd.concat([pd.read_csv(arg.root/PROJECT/f"s{s}"/(name+".csv")) for s in range(10,15)])
            df.to_csv(HERE/(name+".csv"),index=False)
            if name=="metrics":
                df.groupby(["method","stage","seed"]).half.all().to_csv(HERE/"by_seed.csv")
    else:
        run(arg.root,arg.seed)
