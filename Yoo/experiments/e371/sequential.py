"""Learn when to try shielded PI and when to continue after its observed 90 minutes."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e366"))
import authority_rule as authority
s=authority.s
REACTIONS=("end_nh4","end_do","change_nh4","change_do","volume","correction_volume")


@dataclass
class Episode:
    base: s.Data
    timed: np.ndarray
    short_delta: np.ndarray
    reaction: np.ndarray


def load(root,seed,stage):
    d=authority.load(root,seed,stage)
    timed=np.zeros_like(d.paths[:,0])
    reaction=np.zeros((*d.active.shape,len(REACTIONS)))
    for w,world in enumerate(s.WORLDS):
        cell=Path(f"s{seed}")/stage/world
        with np.load(root/"e369_timed_recovery"/cell/"timed.npz") as f:
            np.testing.assert_array_equal(f["day"],d.day)
            np.testing.assert_array_equal(f["member"],np.tile(np.arange(5),12))
            codes=f["code"]
            np.testing.assert_array_equal(codes>0,d.active[w])
            timed[w]=f["trace"]
            idx=np.flatnonzero(codes)
            t=6*((codes[idx]-1)//3)+12
            window=t[:,None]+np.arange(6)
            trial=timed[w,idx[:,None],window]
            np.testing.assert_array_equal(trial,d.paths[w,1,idx[:,None],window])
            start=timed[w,idx,t-1,1:].astype(np.float32).astype(float)
            end=trial[:,-1,1:].astype(np.float32).astype(float)
            baseline=f["audit"][idx[:,None],window,0]
            reaction[w,idx]=np.column_stack((end,end-start,.25*trial[:,:,0].sum(1),
                                             .25*(trial[:,:,0]-baseline).sum(1)))
    change=np.array([[s.physical(tr,e) for e in s.ENDS] for tr in timed]).transpose(0,2,1,3)-d.base
    return Episode(d,timed,change,reaction)


def predicate(rule,values):
    j,cut,low=rule
    return np.full(len(values),low,bool) if j<0 else (values[:,j]<=cut)==low


def candidates(values,features=None):
    indices=list(range(values.shape[1])) if features is None else list(features)
    local=s.rules(values[:,indices][None,:,:],np.ones((1,len(values)),bool))
    rows=[(indices[j] if j>=0 else -1,cut,low) for j,cut,low in local]
    return rows,np.array([predicate(r,values) for r in rows],dtype=float)


def outcomes(total,air_sum,counts):
    # First two dimensions index the two rules, third indexes world/stage and horizon.
    permitted=(total[...,1]<=0)&(total[...,2]<=0)&(total[...,3]<=.05*counts)
    return np.where(permitted.all(axis=-1),(-100*total[...,0]/air_sum).min(axis=-1),-np.inf)


def search(cases, *, start_features=None, continue_features=None):
    pre,post,short,extra,air,counts=[],[],[],[],[],[]
    n_groups=len(cases)*2
    for stage,(item,keep) in enumerate(cases):
        d=item.base
        for w in range(2):
            use=d.active[w,keep]
            pre.append(d.x[w,keep][use])
            post.append(item.reaction[w,keep][use])
            timed=item.short_delta[w,keep][use]
            extend=d.delta[w,keep][use]-timed
            for dest,physical in ((short,timed),(extra,extend)):
                group=np.zeros((len(physical),n_groups,2,4))
                group[:,2*stage+w]=physical
                dest.append(group.reshape(len(group),n_groups*2,4))
            air.extend(d.base[w,keep][:,:,0].sum(0))
            counts.extend([keep.sum()]*2)
    short=np.concatenate(short)
    extra=np.concatenate(extra)
    air=np.asarray(air)
    counts=np.asarray(counts)
    start_rules,start=candidates(np.concatenate(pre),start_features)
    continue_rules,cont=candidates(np.concatenate(post),continue_features)
    best=-np.inf
    always=-np.inf
    # Batch the product of activation and continuation masks to bound working memory.
    for i in range(0,len(start),24):
        first=start[i:i+24]
        on_reward=(first@short.reshape(len(short),-1)).reshape(len(first),*short.shape[1:])
        both=(first[:,None,:]*cont[None,:,:]).reshape(-1,len(short))
        total=(both@extra.reshape(len(extra),-1)).reshape(len(first),len(cont),*extra.shape[1:])
        total+=on_reward[:,None]
        scores=outcomes(total,air,counts)
        always=max(always,scores[:,1].max())  # second candidate is constant on
        a,b=np.unravel_index(np.argmax(scores),scores.shape)
        if scores[a,b]>best+1e-12:
            best=scores[a,b]
            policy=start_rules[i+a],continue_rules[b]
    condition=start_rules.index(policy[0])
    second=continue_rules.index(policy[1])
    use=start[condition].astype(bool)
    actual=short[use].sum(0)+extra[use & cont[second].astype(bool)].sum(0)
    np.testing.assert_allclose(outcomes(actual,air,counts),best,rtol=0,atol=1e-9)
    return policy,best,always


def actions(item,mask,policy):
    d=item.base
    outcome=np.zeros((2,mask.sum()),int)
    for w in range(2):
        start=predicate(policy[0],d.x[w,mask]) & d.active[w,mask]
        outcome[w,start]=1+predicate(policy[1],item.reaction[w,mask][start]).astype(int)
    return outcome


def record_policy(seed,stage,fold,rule,best,always):
    row=dict(seed=seed,stage=stage,fold=fold,worst_pct=best,always_continue_best=always)
    for name,names,(j,cut,low) in zip(("start","continue"),(authority.FEATURES,REACTIONS),rule):
        row.update({name+"_variable":"constant" if j<0 else names[j],name+"_cut":cut,name+"_low":low})
    return row


def evaluate(item,act,seed,stage,rows):
    d=item.base
    for w,world in enumerate(s.WORLDS):
        enabled=d.active[w]
        n1=(act[w]==1).sum()
        n2=(act[w]==2).sum()
        den=max(1,enabled.sum())
        masks={"rule":(act[w]==1,act[w]==2),"matched":(enabled*n1/den,enabled*n2/den),
               "off":(enabled*0,enabled*0),"timed":(enabled,enabled*0),"continue":(enabled*0,enabled)}
        assert not (act[w,~enabled]!=0).any()
        for name,(brief,full) in masks.items():
            periods=(item.short_delta[w]*brief[:,None,None]+d.delta[w]*full[:,None,None]).mean(axis=0)
            base=d.base[w].mean(axis=0)
            if name!="matched":
                trace=np.where(full[:,None,None],d.paths[w,1],np.where(brief[:,None,None],item.timed[w],d.paths[w,0]))
                from_trace=np.stack([s.physical(trace,end).mean(0) for end in s.ENDS])-base
                np.testing.assert_allclose(periods,from_trace,rtol=0,atol=1e-8)
            else:
                np.testing.assert_allclose([brief.sum(),full.sum()],[n1,n2],rtol=0,atol=1e-10)
            for h,end in enumerate(s.ENDS):
                diff=periods[h]
                pct=-100*diff[0]/base[h,0]
                safe=(diff[1:]<=[0.,0.,.05]).all()
                rows.append(dict(seed=seed,stage=stage,world=world,arm=name,end=end,timed=brief.sum(),
                                 continued=full.sum(),**dict(zip(s.MEASURES,diff)),saving_pct=pct,
                                 positive=safe and pct>0,half=safe and pct>=.5))


def run(root):
    metrics,rules,decisions,hindsight=[],[],[],[]
    old=pd.read_csv(authority.HERE/"rules.csv").set_index(["seed","stage","fold"])
    for seed in range(10,15):
        train,check=[load(root,seed,stage) for stage in ("fit","check")]
        weeks=pd.DatetimeIndex(train.base.day).to_period("W").astype(str).to_numpy()
        assert len(set(weeks))==12 and max(train.base.day)<min(check.base.day)
        for stage,item in (("fit",train),("check",check)):
            act=np.full(item.base.active.shape,-1,int)
            for fold in sorted(set(weeks)) if stage=="fit" else ["all"]:
                keep=weeks!=fold
                target=~keep if stage=="fit" else np.ones(len(item.base.day),bool)
                assert set(train.base.day[keep]).isdisjoint(item.base.day[target])
                rule,best,always=search([(train,keep)])
                np.testing.assert_allclose(always,old.loc[(seed,stage,fold),"train_worst_pct"],rtol=0,atol=1e-9)
                act[:,target]=actions(item,target,rule)
                rules.append(record_policy(seed,stage,fold,rule,best,always))
            assert (act>=0).all()
            evaluate(item,act,seed,stage,metrics)
            for w,world in enumerate(s.WORLDS):
                decisions.extend(dict(seed=seed,stage=stage,world=world,day=day,member=i%5,action=int(act[w,i]))
                                 for i,day in enumerate(item.base.day))
        rule,best,always=search([(it,np.ones(len(it.base.day),bool)) for it in (train,check)])
        hindsight.append(record_policy(seed,"pooled","all",rule,best,always))
        print(seed,"verified",best,flush=True)
    metrics=pd.DataFrame(metrics)
    for name,rows in (("metrics",metrics),("rules",rules),("decisions",decisions),("hindsight",hindsight)):
        pd.DataFrame(rows).to_csv(HERE/(name+".csv"),index=False)
    seeds=metrics.groupby(["arm","seed","stage"])[["positive","half"]].all()
    seeds.to_csv(HERE/"by_seed.csv")
    print(seeds.groupby(["arm","seed"]).half.all().groupby("arm").sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
