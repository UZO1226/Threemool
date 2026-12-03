"""Learn probabilities over a fixed anchor and the first four forecast ranks."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e615 import shortlist
from e438.certificate import physical

part=shortlist.part
ENDS=(95,120,191)
EYE=np.eye(5)
METHODS=("table","first","single","global","plan")
WORLDS=("raw","refit")


def load(root,menus,seed,stage):
    frame,cases,_=shortlist.routing.bank(root,seed,stage)
    result=[]
    for world,(day,member,routes,paths,off) in zip(WORLDS,cases):
        g=frame[frame.world==world].reset_index(drop=True).copy()
        groups=menus.query("seed==@seed and stage==@stage and world==@world").groupby(["day","member"])
        labels=np.zeros((len(g),5),int)
        for r,row in g.dropna(subset=["program"]).iterrows():
            offered=groups.get_group((row.day,row.member))
            labels[r]=int(offered.anchor.iloc[0])
            for a in offered[offered["rank"]<=4].itertuples():
                labels[r,int(a.rank)]=a.action
        rr=np.arange(len(g))
        masks=routes[labels,rr[:,None]]
        base=np.stack([physical(off[:,:e]) for e in ENDS],axis=1)
        absolute=np.stack([physical(paths[:,:,:e])[masks,rr[:,None]] for e in ENDS],axis=2)
        result.append((g,absolute-base[:,None],base,labels))
    return result


def solve(effects,fixed):
    # effects axes: group, policy, seed/world/horizon, physical metric
    groups,_,conditions,_=effects.shape
    matrix=effects.reshape(groups*5,-1).T
    limit=np.broadcast_to(part.LIMIT,fixed.shape)
    scale=np.broadcast_to(part.late.tree.SCALE,fixed.shape)
    equality=np.repeat(np.eye(groups),5,axis=1)
    weights=groups*5
    def optimize(objective,A,b,extra):
        eq=np.pad(equality,((0,0),(0,len(extra))))
        sol=linprog(objective,A_ub=A,b_ub=b,A_eq=eq,b_eq=np.ones(groups),
                    bounds=[(0,1)]*weights+extra,method="highs")
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol
    b=(limit-fixed).ravel()
    v=optimize(np.r_[np.zeros(weights),1],np.column_stack((matrix,-scale.ravel())),b,[(0,None)]).fun
    cap=b+(v+1e-7)*scale.ravel()
    air=matrix[::4]
    air_problem=np.vstack((np.column_stack((matrix,np.zeros(len(b)))),np.column_stack((air,-np.ones(conditions)))))
    worst=optimize(np.r_[np.zeros(weights),1],air_problem,np.r_[cap,-fixed[:,0]],[(None,None)]).fun
    objective=np.tile([-1.,0.,0.,0.,0.],groups)
    p=optimize(objective,np.vstack((matrix,air)),np.r_[cap,worst+1e-7-fixed[:,0]],[]).x.reshape(groups,5)
    p=np.clip(p,0,1)
    p/=p.sum(axis=1,keepdims=True)
    measured=fixed+(effects*p[:,:,None,None]).sum(axis=(0,1))
    assert np.max((measured-limit)/scale)<=v+5e-6 and measured[:,0].max()<=worst+5e-6
    return p


def train(banks,cutoff):
    pieces,contexts,worlds,days=[],[],[],[]
    for g,delta,base,_ in banks:
        mask=g.day.to_numpy(dtype="datetime64[D]")+1<cutoff
        if g.loc[mask,"day"].nunique()<2:
            return EYE[0],EYE[0],{},[]
        cost=delta[mask,:,:2].copy()/mask.sum()
        cost[...,0]*=100/base[mask,:2,0].mean(axis=0)
        pieces.append(cost)
        contexts.append(g.loc[mask,"parent"].fillna(-1).to_numpy(int))
        worlds.extend(g.loc[mask,"world"])
        days.extend(g.loc[mask,"day"])
    dates=sorted(set(days))
    global_cost=np.concatenate([c.sum(axis=0) for c in pieces],axis=1)
    fixed=np.zeros_like(global_cost[0])
    p=solve(global_cost[None],fixed)[0]
    violation,air=part.late.tree.direct.scores((global_cost-part.LIMIT)/part.late.tree.SCALE)
    single=min(range(5),key=lambda a:(violation[a],air[a],a))
    availability=pd.DataFrame(dict(parent=np.concatenate(contexts),world=worlds,day=days))
    counts=availability.groupby(["parent","world"]).day.nunique().unstack(fill_value=0)
    supported=sorted(i for i in counts.index if i>=0 and counts.loc[i].min()>=2)
    rules={}
    if supported:
        effects=np.stack([np.concatenate([cost[parent==i].sum(axis=0) for cost,parent in zip(pieces,contexts)],axis=1) for i in supported])
        fixed=((global_cost-effects.sum(axis=0))*p[:,None,None]).sum(axis=0)
        rules=dict(zip(supported,solve(effects,fixed)))
    return EYE[single],p,rules,dates


def metric_rows(delta,base,prob,key):
    avg=(delta*prob[:,:,None,None]).sum(axis=1).mean(axis=0)
    for j,end in enumerate(ENDS):
        v=avg[j]
        saving=-100*v[0]/base[:,j,0].mean()
        water=(v[1:]<=part.LIMIT[1:]+1e-9).all()
        yield dict(**key,end=end,saving=saving,water=water,half=water and saving>=.5-1e-9,
                   **dict(zip(("air","nh","do","mean_nh"),v)))


def run(root,pilot):
    menus=part.read(shortlist.HERE/"menus.csv")
    bank={(seed,stage):load(root,menus,seed,stage) for seed in range(10,15) for stage in ("fit","check")}
    donors=[block for (seed,stage),blocks in bank.items() if stage=="fit" for block in blocks]
    @lru_cache(None)
    def policy(cutoff):
        return train(donors,cutoff)
    calendar=sorted({d for blocks in bank.values() for g,*_ in blocks for d in g.day})
    rng=np.random.default_rng(616)
    uniforms=pd.DataFrame(rng.random((len(calendar),128)),index=calendar)
    ref=part.read(shortlist.direct.HERE/"metrics.csv").query("anchor=='constant'").set_index(["seed","stage","world","method","end"])
    metrics,draws,records=[],[],[]
    for (seed,stage),blocks in bank.items():
        for world,(g,delta,base,labels) in zip(WORLDS,blocks):
            rr=np.arange(len(g))
            for method in METHODS:
                prob=np.tile(EYE[0],(len(g),1))
                key=dict(seed=seed,stage=stage,world=world,method=method)
                for r,row in g.dropna(subset=["program"]).iterrows():
                    date=min(g.day) if stage=="check" else row.day
                    cutoff=part.late.gate.monday(np.datetime64(date,"D"))
                    single,shared,rules,dates=policy(cutoff)
                    prob[r]={"table":EYE[0],"first":EYE[1],"single":single,"global":shared,
                             "plan":rules.get(int(row.parent),shared)}[method]
                    records.append(dict(**key,day=row.day,member=row.member,parent=int(row.parent),cutoff=str(cutoff),
                                        days=len(dates),latest=dates[-1] if dates else "",local=int(row.parent) in rules,
                                        **{f"p{i}":prob[r,i] for i in range(5)},
                                        **{f"a{i}":labels[r,i] for i in range(5)}))
                rows=list(metric_rows(delta,base,prob,key))
                metrics.extend(rows)
                if method in ("table","first"):
                    for row in rows:
                        orig=ref.loc[seed,stage,world,"table" if method=="table" else "all",row["end"]]
                        cols=["air","nh","do","mean_nh","saving"]
                        np.testing.assert_allclose([row[k] for k in cols],orig[cols].to_numpy(float),rtol=0,atol=1e-8)
                if method in ("global","plan"):
                    cdf=prob.cumsum(axis=1)
                    cdf[:,-1]=1.
                    picks=(uniforms.loc[g.day].to_numpy()[:,:,None]>=cdf[:,None,:]).sum(axis=2)
                    for draw,choice in enumerate(picks.T):
                        draws.extend(metric_rows(delta,base,EYE[choice],key|dict(draw=draw)))
            if pilot:
                return
    for name,data in (("metrics",metrics),("lottery",draws),("decisions",records)):
        pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.pilot)
