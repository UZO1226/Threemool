"""Aggregate two-stage aeration policies fitted after holding out entire days."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e654 import update as prior

fb, policy = prior.fb, prior.policy


def learn(data, obs, later, train, days, fixed=None):
    if fixed is None:
        mask = np.isin(np.arange(len(days)),train)
        x,c1 = fb.cluster.classify(obs,mask & data.unique[:,1],days)
        covered = mask[:,None] & data.unique & (data.y[:,:,-1]>0)
        y,c2 = fb.cluster.classify(later,covered,np.broadcast_to(days[:,None],covered.shape))
        fixed = x,y,bool(c1),bool(c2)
    x,y,ready1,ready2 = fixed
    a,b = fb.fit(data,train,x,y,prior.FIRST if ready1 else prior.FIRST[:1],
                 prior.LAST if ready2 else prior.LAST[:1]) if len(train) else (prior.FIRST[0],prior.LAST[0])
    return fixed,a,b


def tally(ballots):
    parents = ballots//2
    counts = np.stack([(parents==p).sum(axis=0) for p in range(4)],axis=1)
    winner = counts.argmax(axis=1)
    eligible = (parents==winner) & (winner!=3)
    high = ((ballots%2==1)&eligible).sum(axis=0)
    low = eligible.sum(axis=0)-high
    arms = np.where(winner==3,6,2*winner+(high>low))
    return arms,counts,low,high


def run(root,pilot):
    data,obs,state,novel = fb.prev.load(root)
    later = fb.cluster.histories(root,data)[1]
    frame = data.frame
    days = frame.day.to_numpy()
    dates = pd.to_datetime(frame.day)
    cuts = dates.where(frame.stage.eq("fit"),dates[frame.stage.eq("check")].min())
    cuts -= pd.to_timedelta(cuts.dt.weekday,unit="D")
    original = pd.read_csv(HERE.parent/"e653/decisions.csv").query("width==4").set_index(policy.KEY+policy.ID)
    history = pd.read_csv(HERE.parent/"e653/rules.csv",dtype={"early":str,"late":str}).query("width==4").set_index("cutoff")
    logs,rules = [],[]
    for cutoff,rows in frame.groupby(cuts).indices.items():
        train = np.flatnonzero(frame.stage.eq("fit") & (dates+pd.Timedelta(days=1)<cutoff))
        fit_dates = np.unique(days[train])
        if pilot:
            if str(cutoff.date())!="2021-07-26":
                continue
            rows = rows[frame.seed.to_numpy()[rows]==11]
        cut = str(cutoff.date())
        fixed,a,b = learn(data,obs,later,train,days)
        x,y = fixed[:2]
        np.testing.assert_array_equal(x[rows],state[rows])
        assert ("".join(map(str,a)),"".join(map(str,b)))==tuple(history.loc[cut,["early","late"]])
        single = prior.choose(x[rows],y[rows],a,b)
        index = pd.MultiIndex.from_frame(frame.iloc[rows][policy.KEY+policy.ID])
        np.testing.assert_array_equal(single,original.loc[index,"arm"])
        for mode in ("single","outcomes","both"):
            ballots = []
            if mode=="single" or len(fit_dates)<3:
                ballots.append(single)
                omitted = ["none"]
            else:
                omitted = fit_dates
                for date in omitted:
                    subset = train[days[train]!=date]
                    assert len(np.unique(days[subset]))==len(fit_dates)-1
                    setting,p,q = learn(data,obs,later,subset,days,fixed if mode=="outcomes" else None)
                    xx,yy = setting[:2]
                    ballots.append(prior.choose(xx[rows],yy[rows],p,q))
                    rules.append(dict(cutoff=cut,method=mode,omit=date,days=len(fit_dates)-1,
                                      first="".join(map(str,p)),last="".join(map(str,q))))
            votes = np.stack(ballots)
            arms,counts,low,high = tally(votes)
            encoded = ["".join(map(str,v)) for v in votes.T]
            logs.append(frame.iloc[rows].assign(row=rows,cutoff=cut,method=mode,ballots=encoded,
                            folds=len(omitted),max_first=counts.max(axis=1),low60=low,high60=high,
                            arm=arms,novel=(arms==6)&novel[rows]))
    logs = pd.concat(logs)
    scores = []
    for key,g in logs.groupby(policy.KEY+["method"]):
        rows = g.row.to_numpy()
        tag = dict(zip(policy.KEY+["method"],key))
        direct = np.eye(7)[g.arm]
        weights = direct.copy()
        available = (data.y[rows,:,-1]>0)@np.array([1,2,4])
        for idx in g.groupby([g.day,g.category,available]).indices.values():
            weights[idx] = direct[idx].mean(axis=0)
            np.testing.assert_allclose(weights[idx].sum(axis=0),direct[idx].sum(axis=0))
        for control,w in (("policy",direct),("matched",weights)):
            scores.extend(fb.cluster.metrics(data,rows,w,tag|dict(control=control)))
    table = pd.DataFrame(scores)
    seeds = table.groupby(["method","control","seed","stage"]).half.all().unstack("stage")
    seeds["joint"] = seeds.all(axis=1)
    print(table.groupby(["method","control","stage","end"]).half.sum().unstack(["stage","end"]))
    if not pilot:
        for name,items in (("by_seed",seeds.reset_index()),("metrics",table),("decisions",logs.drop(columns="row")),("rules",rules)):
            pd.DataFrame(items).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.root,args.pilot)
