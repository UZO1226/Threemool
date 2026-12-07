"""Estimate the value of starting a pulse conditional on a learned follow-up policy."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e716"))
import response_contrast as second
from second_pulse import Followup, PRE, POST, KEYS, OUTCOMES, pi, guard
from capture import FEATURES, features

PROJECT = second.ROOT_PROJECT


def read(root, part):
    original = pd.concat(pd.read_csv(root/"e711_paired_state_effect"/f"s{s}"/f"{part}.csv")
                         for s in range(10,15))
    return second.load(root,part).merge(original[KEYS+FEATURES],on=KEYS,validate="one_to_one")


def next_mask(frame, models):
    mask = np.zeros(len(frame),bool)
    ok = frame.possible.to_numpy()
    if ok.any():
        mask[ok] = second.select(frame.loc[ok,PRE+POST].to_numpy(),models)
    return mask


def fit(train):
    train = train[(train.end==120) & (train.t>=0)].reset_index(drop=True).copy()
    dates = sorted(train.day.unique())
    assert len(dates)==19
    holdout_decisions = np.zeros(len(train),bool)
    visited = np.zeros(len(train),int)
    for fold in np.array_split(dates,3):
        keep = ~pd.to_datetime(train.day).between(pd.Timestamp(str(fold[0]))-pd.Timedelta(days=1),
                                                   pd.Timestamp(str(fold[-1]))+pd.Timedelta(days=1))
        rules = second.fit(train[keep],PRE+POST)
        held = train.day.isin(fold)
        assert not (keep & held).any()
        visited += held.to_numpy()
        holdout_decisions[held] = next_mask(train[held], rules)
    np.testing.assert_array_equal(visited,1)
    train["start_value"] = train.single_delta_air + holdout_decisions*train.extra_delta_air
    fitted = {}
    for mode, target in [("single","single_delta_air"),("backward","start_value")]:
        fitted[mode] = []
        for world in ("raw","refit"):
            g=train[train.world==world]
            weights=1/g.groupby("day").member.transform("size")
            weights/=weights.mean()
            model=make_pipeline(StandardScaler(),Ridge(alpha=10))
            model.fit(g[FEATURES].to_numpy(),g[target],standardscaler__sample_weight=weights,ridge__sample_weight=weights)
            fitted[mode].append(model)
    return fitted


def evaluate(data, first_rules, next_rules, period):
    data=data.copy()
    second_ok=next_mask(data,next_rules)
    possible=data.t.ge(0).to_numpy()
    masks={}
    for key, models in first_rules.items():
        start=np.zeros(len(data),bool)
        start[possible]=second.select(data.loc[possible,FEATURES].to_numpy(),models)
        masks[key]=start
    scores, logs=[],[]
    for mode, start, follow in [("single",masks["single"],np.zeros(len(data),bool)),
                                 ("same_start_stop",masks["backward"],np.zeros(len(data),bool)),
                                 ("backward",masks["backward"],masks["backward"] & second_ok)]:
        assert not (follow & ~start).any()
        rows=data[KEYS+["baseline_air"]].copy()
        rows["start"],rows["follow"]=start,follow
        for k in OUTCOMES:
            rows[k]=start*data["single_"+k]+follow*data["extra_"+k]
        groups=rows.groupby(["world","seed","end"])
        means=groups[OUTCOMES+["baseline_air"]].mean().join(groups[["start","follow"]].sum())
        means["saving"]=-100*means.delta_air/means.baseline_air
        means["passed"]=(means.saving>=.5-1e-9)&(means.nh<=1e-9)&(means["do"]<=1e-9)&(means.mean_nh<=.05+1e-9)
        scores.append(means.assign(mode=mode,period=period).reset_index())
        if mode=="backward":
            logs.append(rows[rows.end==120][KEYS+["start","follow"]])
    return pd.concat(scores),pd.concat(logs)


def run(root):
    early=read(root,"early")
    dates=sorted(early.day.unique())
    rules=fit(early[early.day.isin(dates[:19])])
    nxt=joblib.load(root/PROJECT/"models.joblib")["post"]
    joblib.dump(rules,root/PROJECT/"start.joblib")
    results,logs=[],[]
    for period,frame in [("sep",early[early.day.isin(dates[20:])]),("oct_nov",read(root,"late"))]:
        r,l=evaluate(frame,rules,nxt,period)
        results.append(r)
        logs.append(l)
    scores=pd.concat(results)
    scores.to_csv(HERE/"metrics.csv",index=False)
    scores.groupby(["seed","mode"]).passed.all().unstack().to_csv(HERE/"by_seed.csv")
    pd.concat(logs).to_csv(HERE/"actions.csv",index=False)
    print(scores[scores.end==120].groupby(["period","mode","world"])[["saving","nh","do","start","follow"]].mean().round(3))


def verify(root):
    recorded=pd.read_csv(HERE/"actions.csv").query("day >= '2021-10-01'")
    seed=int(recorded.groupby("seed").follow.sum().idxmax())
    study=pi.HistoricalStudy(seed,root/PROJECT)
    dates=list(study.dates["late"][:-1])
    n=5*len(dates)
    bank,_=guard.alarms()
    first_rules=joblib.load(root/PROJECT/"start.joblib")["backward"]
    next_rules=joblib.load(root/PROJECT/"models.joblib")["post"]
    stored=second.load(root,"late").query("seed==@seed")
    checks=[]
    for world in ("raw","refit"):
        def first(t,changed,obs,trend,base,cut):
            return second.select(features(np.flatnonzero(changed),obs,trend,base,cut),first_rules)
        cb=Followup(n,lambda x:second.select(x,next_rules))
        episodes,(base,active),_=guard.simulate(study,world,dates,bank,first_only_log=[],accept_first=first,followup=cb)
        pairs=pd.MultiIndex.from_tuples(episodes,names=["day","member"])
        log=recorded.query("seed==@seed and world==@world").set_index(["day","member"]).loc[pairs]
        np.testing.assert_array_equal(cb.at>=0,log.start)
        np.testing.assert_array_equal(cb.applied,log.follow)
        effects=guard.endpoints(active)-guard.endpoints(base)
        for j,end in enumerate((95,120)):
            branch=stored.query("world==@world and end==@end").set_index(["day","member"]).loc[pairs]
            both=np.stack([log.start*branch["single_"+k]+log.follow*branch["extra_"+k] for k in OUTCOMES],axis=1)
            err=np.max(abs(effects[:,j]-both))
            np.testing.assert_allclose(err,0,atol=1e-7,rtol=0)
            checks.append(dict(world=world,seed=seed,end=end,paths=n,start=int(log.start.sum()),
                               follow=int(log.follow.sum()),error=err))
    pd.DataFrame(checks).to_csv(HERE/"live_check.csv",index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    (verify if args.verify else run)(args.root)
