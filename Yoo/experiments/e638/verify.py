"""Replay physical branches and refit the saved first decisions from historical outcomes."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e632 import verify as scalar

joint = scalar.joint
KEY = joint.KEY
ID = joint.ID


def predict(rule, obs, live):
    field, threshold, above = rule
    switch = above if field=="constant" else (obs[:,joint.FIELDS.index(field)]>threshold)==above
    return live & switch


def verify(root):
    log = pd.read_csv(HERE/"decisions.csv",float_precision="round_trip").groupby(KEY)
    rules = pd.read_csv(HERE/"rules.csv",float_precision="round_trip").set_index(["cutoff","scope"])
    tails = pd.read_csv(scalar.HERE/"rules.csv",float_precision="round_trip").query("mode=='both'").groupby("cutoff")
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(KEY+["method","end"])
    observations, forks, low, high, bases, identities = [], [], [], [], [], []
    for key,case in scalar.cases(root):
        index, _, reading, allowed, _, base, delta, _ = case
        rr = np.arange(len(index))
        rows = log.get_group(key).set_index(ID).loc[index].reset_index()
        live = allowed[:,0,0]
        np.testing.assert_array_equal(live,rows.live)
        ranks = np.zeros((len(rows),2),int)
        for date,idx in rows.groupby("cutoff").indices.items():
            tail = tails.get_group(date).sort_values("slot")
            order = np.flatnonzero(tail.ordered.to_numpy())
            later = list(tail[["field","threshold","above"]].itertuples(index=False,name=None))[1:]
            for choice in (0,1):
                _,ranks[idx,choice] = scalar.replay(case,idx,[("constant",0,bool(choice)),*later],order)
            for method,scope in (("pooled","pooled"),("local",str(key[0]))):
                rule = rules.loc[(date,scope),["field","threshold","above"]]
                np.testing.assert_array_equal(predict(tuple(rule),reading[idx,0,0],live[idx]),rows.iloc[idx][method])
        np.testing.assert_array_equal(ranks, rows[["low_rank","high_rank"]])
        for method in ("original","low","high","local","pooled","matched"):
            p = rows[method].to_numpy()
            if method=="matched":
                for _,idx in rows.groupby("day").indices.items():
                    active = idx[live[idx]]
                    if len(active):
                        np.testing.assert_allclose(p[active],rows.iloc[active].local.sum()/len(active),atol=1e-15,rtol=0)
                assert (p[~live]==0).all()
            actual = ((1-p[:,None,None])*delta[rr,ranks[:,0]] + p[:,None,None]*delta[rr,ranks[:,1]]).mean(axis=0)
            for j,end in enumerate(joint.ENDS):
                result = metrics.loc[(*key,method,end)]
                saving = -100*actual[j,0]/base[:,j,0].mean()
                np.testing.assert_allclose(result[scalar.plant.COLS+["saving"]].to_numpy(float),
                                           np.r_[actual[j],saving],atol=1e-8,rtol=0)
                assert result.half == (saving>=.5-1e-9 and (actual[j,1:]<=joint.LIMIT[1:]+1e-9).all())
        observations.extend(reading[:,0,0])
        forks.extend(live)
        low.extend(delta[rr,ranks[:,0]])
        high.extend(delta[rr,ranks[:,1]])
        bases.extend(base)
        identities.append(rows)
    frame = pd.concat(identities,ignore_index=True)
    obs,live,low,high,base = map(np.asarray,(observations,forks,low,high,bases))
    first_check = frame.loc[frame.stage=="check","day"].min()
    dates = pd.to_datetime(frame.day)
    weeks = pd.to_datetime(frame.day.where(frame.stage=="fit",first_check))
    np.testing.assert_array_equal((weeks-pd.to_timedelta(weeks.dt.weekday,unit="D")).dt.strftime("%Y-%m-%d"),frame.cutoff)
    for (date,scope), saved in rules.iterrows():
        past = (frame.stage=="fit") & (dates+pd.Timedelta(days=1)<pd.Timestamp(date))
        candidates = [("constant",0.,False)]
        if frame.loc[past,"day"].nunique()>=2:
            candidates.append(("constant",0.,True))
            if (past & live).any():
                med = np.median(obs[past & live],axis=0)
                candidates.extend((f,float(m),a) for f,m in zip(joint.FIELDS,med) for a in (False,True))
        train = past if scope=="pooled" else past & (frame.seed==int(scope))
        assert saved.days==frame.loc[train,"day"].nunique() and saved.rows==train.sum() and saved.forks==live[train].sum()
        groups = list(frame[train].groupby(KEY).groups.values())
        def score(rule):
            take = predict(rule,obs,live)
            if not groups:
                return (0,0,0,0)
            residuals = []
            for ids in groups:
                delta = np.where(take[ids,None,None],high[ids],low[ids]).mean(axis=0)
                delta[:,0] *= 100/base[ids,:,0].mean(axis=0)
                residuals.append((delta-joint.LIMIT)/joint.SCALE)
            z = np.asarray(residuals)
            return (round(max(0.,z.max()),10),round(z[...,0].max(),10),take[train].sum(),rule[0]!="constant")
        chosen = min(candidates,key=score)
        assert (saved.field, saved.above)==(chosen[0],chosen[2])
        np.testing.assert_allclose(saved.threshold,chosen[1],atol=1e-12,rtol=0)
    assert len(frame)==1200 and len(metrics)==240
    print(f"Verified {len(rules)} weekly fits, 2,400 branch routes and {len(metrics)} endpoints.")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
