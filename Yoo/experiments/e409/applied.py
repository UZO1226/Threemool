"""Compare training dates and upstream schedules without changing the continuation search."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import collect

prior=collect.prior
HERE=Path(__file__).resolve().parent
PROJECT="e409_frozen_tree"


def samples(root,seed,world,days):
    cols={k:[] for k in ("code","before","response","cost","neutral")}
    for d in days:
        with np.load(root/collect.PROJECT/f"s{seed}"/world/(str(d)+".npz")) as f:
            np.testing.assert_array_equal(f["day"],[d]*5)
            np.testing.assert_array_equal(f["member"],np.arange(5))
            for k,vals in cols.items():
                vals.append(f[k].swapaxes(0,1) if k=="cost" else f[k])
    return {k:np.concatenate(v) for k,v in cols.items()}


def fit(data,method):
    blocks,features=[],[]
    for i,group in enumerate(data):
        ref=group["neutral"]
        delta=group["cost"]-ref[:,None]
        legal=group["code"]>0
        assert not delta[~legal].any()
        delta[...,0]*=100/ref[:,:,0].mean(0)
        cost=np.zeros((legal.sum(),3,4,4))
        cost[:,:,i*2:i*2+2]=delta[legal]/len(ref)
        blocks.append(cost)
        features.append(group[method][legal])
    return prior.tree.fit(np.concatenate(features),np.concatenate(blocks))


def recorded(c):
    return dict(code=c.code,neutral=collect.physical(c.neutral),cost=collect.physical(c.paths).swapaxes(0,1),**c.x)


def train_and_check(root,seed):
    front=prior.selected_front()
    study=prior.model.pi.HistoricalStudy(seed,root/PROJECT)
    original={w:prior.load(root,seed,"fit",w,front) for w in prior.model.pi.WORLDS}
    checks={w:prior.load(root,seed,"check",w,front) for w in prior.model.pi.WORLDS}
    days12=original["raw"].day[::5]
    with np.load(root/"e324_interleaved_starts"/f"s{seed}"/"rules_check.npz") as f:
        days83=f["training_days"][:-1]
    assert len(days83)==83 and set(days12)<=set(days83)
    previous=pd.read_csv(prior.HERE/"rules.csv").query("stage=='check' and seed==@seed").set_index("method")
    actual=pd.read_csv(prior.HERE/"metrics.csv").query("stage=='check' and seed==@seed").set_index(["world","method","end"])
    rules,metrics,decisions,schedules=[],[],[],[]
    for cohort,dates in (("historical12",days12),("frozen12",days12),("frozen83",days83)):
        days=dates[prior.eligible(dates,checks["raw"].day,False)]
        assert len(days)==len(dates)
        data=[]
        for w,c in original.items():
            group=recorded(c) if cohort=="historical12" else samples(root,seed,w,days)
            data.append(group)
            if cohort=="frozen12":
                map_start=lambda code:np.where(code,6*((code-1)//3)+12,120)
                before,after=map_start(c.code[::5]),map_start(group["code"][::5])
                schedules.extend(dict(seed=seed,world=w,day=d,old_start=a,frozen_start=b,match=a==b)
                                 for d,a,b in zip(days,before,after))
                same=np.repeat(before==after,5)
                for k in ("cost","neutral","before","response"):
                    np.testing.assert_array_equal(recorded(c)[k][same],group[k][same])
        for method in prior.METHODS:
            rule,score=fit(data,method)
            if cohort=="historical12":
                assert json.loads(json.dumps(asdict(rule)))==json.loads(previous.loc[method,"rule"])
                old=previous.loc[method,"optimum"]
                assert (not np.isfinite(score))==pd.isna(old)
                if np.isfinite(score):
                    np.testing.assert_allclose(score,old,atol=1e-8,rtol=0)
            rules.append(dict(seed=seed,cohort=cohort,method=method,days=len(days),optimum=score if np.isfinite(score) else None,
                              rule=json.dumps(asdict(rule))))
            for w,c in checks.items():
                active=c.code>0
                picks=np.where(active,rule.predict(c.x[method]),0)
                if cohort!="historical12":
                    expanded=np.full(len(picks),rule,object)
                    trace=prior.replay(study,"check",w,c,front,expanded,picks,method)
                    prior.model.pi.publish(study.out/(cohort+"_"+method+"_"+w+".npz"),day=c.day,member=c.member,
                                           code=c.code,action=picks,trace=trace)
                else:
                    trace=c.paths[picks,np.arange(len(picks))]
                decisions.extend(dict(seed=seed,cohort=cohort,method=method,world=w,day=d,member=m,active=b,
                                      choice=prior.model.mag.MENU[a]) for d,m,b,a in zip(c.day,c.member,active,picks))
                freq=np.bincount(picks[active],minlength=3)/active.sum()
                for end in prior.capacity.ENDS:
                    values=prior.capacity.report.physical(c.paths,end)
                    ref=prior.capacity.report.physical(c.neutral,end).mean(0)
                    expected=(freq@values[:,active].sum(1)+values[0,~active].sum(0))/len(active)
                    means={method:prior.capacity.report.physical(trace,end).mean(0),method+"_random":expected}
                    if method=="response":
                        means.update((n,v.mean(0)) for n,v in zip(prior.model.mag.MENU,values))
                    for name,mean in means.items():
                        diff=mean-ref
                        pct=-100*diff[0]/ref[0]
                        safe=(diff[1:]<=prior.capacity.LIMIT[1:]+1e-9).all()
                        half=safe and pct>=.5
                        if cohort=="historical12" or name in prior.model.mag.MENU:
                            orig=actual.loc[w,name,end]
                            np.testing.assert_allclose(orig.saving_pct,pct,atol=1e-8,rtol=0)
                            assert orig.safe==safe and orig.half==half
                        metrics.append(dict(seed=seed,cohort=cohort,method=name,world=w,end=end,saving_pct=pct,safe=safe,half=half,
                                            **dict(zip(prior.capacity.report.MEASURES,diff))))
    for name,rows in (("metrics",metrics),("decisions",decisions),("rules",rules),("schedules",schedules)):
        pd.DataFrame(rows).to_csv(study.out/(name+".csv"),index=False)
    print(seed,"verified",flush=True)


def summarize(root):
    for name in ("metrics","decisions","rules","schedules"):
        df=pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/(name+".csv")) for s in range(10,15)])
        df.to_csv(HERE/(name+".csv"),index=False)
        if name=="metrics":
            df.groupby(["cohort","method","seed"]).half.all().to_csv(HERE/"by_seed.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    args=p.parse_args()
    if args.seed is None:
        summarize(args.root)
    else:
        train_and_check(args.root,args.seed)
