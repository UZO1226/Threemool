"""Choose the last 60 minutes using a week-withheld, constrained response tree."""
import argparse
from dataclasses import asdict,dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import tree

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e407"))
import stages
model=stages.model
capacity=model.capacity
PROJECT="e408_response_tree"
METHODS=("before","response")


@dataclass
class Case:
    day: np.ndarray
    member: np.ndarray
    code: np.ndarray
    x: dict
    paths: np.ndarray
    neutral: np.ndarray


def selected_front():
    df=pd.read_csv(stages.HERE/"by_seed.csv")
    count=df.groupby("front").half.sum()
    return next(front for front in ("off","both","raise") if count[front]>=4)


def signals(path,code):
    ix=np.flatnonzero(code)
    start=6*((code[ix]-1)//3)+12
    x={}
    for method,end in (("before",start-1),("response",start+1)):
        past=path[ix,end-2,1:].astype(np.float32).astype(float)
        now=path[ix,end,1:].astype(np.float32).astype(float)
        air=.25*(path[ix,end-1,0]+path[ix,end,0])
        x[method]=np.zeros((len(code),3))
        x[method][ix]=np.column_stack((now-past,air))
    return x


def load(root,seed,stage,world,front):
    day,member,code,neutral,options=stages.load_choices(root,seed,stage,world)
    paths=options[front]
    x=signals(paths[0],code)
    for path in paths[1:]:
        other=signals(path,code)
        for key in x:
            np.testing.assert_array_equal(x[key],other[key])
    return Case(day,member,code,x,paths,neutral)


def eligible(train_days,target_days,leave_week):
    train=pd.to_datetime(train_days)
    target=pd.to_datetime(target_days)
    one=pd.Timedelta(days=1)
    occupied=target.union(target+one)
    keep=~train.isin(occupied)&~(train+one).isin(occupied)
    if leave_week:
        keep &= ~train.to_period("W").isin(target.to_period("W"))
    assert not train[keep].intersection(occupied).size and not (train[keep]+one).intersection(occupied).size
    return keep


def fit(cases,keep,method):
    blocks,features=[],[]
    for i,c in enumerate(cases.values()):
        cost=capacity.contributions(c.paths[:,keep],c.neutral[keep])
        on=c.code[keep]>0
        assert not cost[~on].any()
        val=np.zeros((on.sum(),3,4,4))
        val[:,:,i*2:i*2+2]=cost[on]
        blocks.append(val)
        features.append(c.x[method][keep][on])
    return tree.fit(np.concatenate(features),np.concatenate(blocks))


def replay(study,stage,world,c,front,rules,expected,method):
    start=np.where(c.code,6*((c.code-1)//3)+12,120)
    x=np.zeros((len(start),3))
    nhdo=np.zeros((len(start),2))
    choices=np.zeros(len(start),int)
    visits=np.zeros((len(start),2),int)
    def switch(t,obs,log,base,goal,candidate,accepted):
        first=np.flatnonzero(start==t)
        if len(first):
            nhdo[first]=np.column_stack((obs[first,0],obs[first,2:5].max(1)))
            if method=="before":
                past=log[-3][first,1:].astype(np.float32).astype(float)
                x[first]=np.column_stack((nhdo[first]-past,.25*(log[-2][first,0]+log[-1][first,0])))
            visits[first,0]+=1
        rows=np.flatnonzero(start+2==t)
        if len(rows):
            if method=="response":
                now=np.column_stack((obs[rows,0],obs[rows,2:5].max(1))).astype(float)
                x[rows]=np.column_stack((now-nhdo[rows],.25*(log[-1][rows,0]+log[-2][rows,0])))
            np.testing.assert_array_equal(x[rows],c.x[method][rows])
            for i in rows:
                choices[i]=rules[i].predict(x[i:i+1])[0]
            visits[rows,1]+=1
        mode=np.where(t==start,1,np.where(t==start+1,model.controller.NAMES.index(front),model.mag.IDS[choices]))
        take=(((mode&1)>0)&(candidate<base))|(((mode&2)>0)&(candidate>base))
        return (t>=start)&(t<start+6)&take
    trace,_=model.pi.simulate(study,world,study.dates[stage],c.code,"both",initial_pulse=False,recovery_switch=switch)
    np.testing.assert_array_equal(visits,np.repeat((c.code>0)[:,None],2,axis=1))
    np.testing.assert_array_equal(choices,expected)
    np.testing.assert_array_equal(trace,c.paths[expected,np.arange(len(start))])
    return trace


def run(root,seed):
    front=selected_front()
    study=model.pi.HistoricalStudy(seed,root/PROJECT)
    train={w:load(root,seed,"fit",w,front) for w in model.pi.WORLDS}
    baseline=train["raw"]
    np.testing.assert_array_equal(baseline.day,train["refit"].day)
    records,metrics,decisions=[],[],[]
    for stage in ("fit","check"):
        data=train if stage=="fit" else {w:load(root,seed,stage,w,front) for w in model.pi.WORLDS}
        weeks=pd.DatetimeIndex(data["raw"].day).to_period("W").astype(str).to_numpy()
        for method in METHODS:
            rules=np.full(len(weeks),None,object)
            for fold in sorted(set(weeks)) if stage=="fit" else ["all"]:
                use=weeks==fold if stage=="fit" else np.ones(len(weeks),bool)
                keep=eligible(baseline.day,data["raw"].day[use],stage=="fit")
                rule,value=fit(train,keep,method)
                rules[use]=rule
                records.append(dict(seed=seed,front=front,stage=stage,method=method,fold=fold,dates=len(set(baseline.day[keep])),
                                    optimum=value if np.isfinite(value) else None,rule=json.dumps(asdict(rule))))
            for w,c in data.items():
                on=c.code>0
                picks=np.array([r.predict(row[None])[0] if enabled else 0 for r,row,enabled in zip(rules,c.x[method],on)])
                trace=replay(study,stage,w,c,front,rules,picks,method)
                model.pi.publish(study.out/(stage+"_"+w+"_"+method+".npz"),day=c.day,member=c.member,code=c.code,
                                 action=picks,trace=trace)
                decisions.extend(dict(seed=seed,stage=stage,world=w,method=method,day=d,member=m,active=b,
                                      choice=model.mag.MENU[a]) for d,m,b,a in zip(c.day,c.member,on,picks))
                for end in capacity.ENDS:
                    values=capacity.report.physical(c.paths,end)
                    ref=capacity.report.physical(c.neutral,end).mean(0)
                    freq=np.bincount(picks[on],minlength=3)/on.sum()
                    expected=(freq@values[:,on].sum(1)+values[0,~on].sum(0))/len(on)
                    avg={method:capacity.report.physical(trace,end).mean(0),method+"_random":expected}
                    if method=="response":
                        avg.update((n,v.mean(0)) for n,v in zip(model.mag.MENU,values))
                    for name,physical in avg.items():
                        d=physical-ref
                        pct=-100*d[0]/ref[0]
                        safe=(d[1:]<=capacity.LIMIT[1:]+1e-9).all()
                        metrics.append(dict(seed=seed,stage=stage,world=w,method=name,end=end,saving_pct=pct,safe=safe,
                                            half=safe and pct>=.5,**dict(zip(capacity.report.MEASURES,d))))
    for name,rows in (("metrics",metrics),("decisions",decisions),("rules",records)):
        pd.DataFrame(rows).to_csv(study.out/(name+".csv"),index=False)
    print(seed,"verified",flush=True)


def summarize(root):
    for name in ("metrics","decisions","rules"):
        df=pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/(name+".csv")) for s in range(10,15)])
        df.to_csv(HERE/(name+".csv"),index=False)
        if name=="metrics":
            df.groupby(["method","stage","seed"]).half.all().to_csv(HERE/"by_seed.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    args=p.parse_args()
    tree.test()
    if args.seed is None:
        summarize(args.root)
    else:
        run(args.root,args.seed)
