"""Jointly learn feedback at two clocks and an optional recovery program."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e651 import program_policy as prev

cluster, policy = prev.cluster, prev.policy


def fit(data, train, x, y, early, late):
    shape = len(early),len(late)
    worst, air = np.zeros(shape),np.full(shape,-np.inf)
    for subset in data.frame.iloc[train].groupby(policy.KEY).indices.values():
        rows = train[subset]
        total = np.zeros((*shape,2,4))
        for s in range(4):
            take = rows[x[rows]==s]
            costs = np.zeros((4,len(late),2,4))
            for parent in range(3):
                for reached in range(4):
                    r = take[y[take,parent]==reached]
                    costs[parent] += data.delta[r,2*parent:2*parent+2].sum(axis=0)[late[:,reached]]
            costs[3] = data.delta[take,6].sum(axis=0)
            total += costs[early[:,s]]
        total /= len(rows)
        total[...,0] *= 100/data.neutral[rows,:,0].mean(axis=0)
        norm = (total-policy.LIMIT)/policy.SCALE
        worst = np.maximum(worst,norm.max(axis=(2,3)))
        air = np.maximum(air,norm[...,0].max(axis=2))
    complexity = np.add.outer([len(set(t)) for t in early],[len(set(t)) for t in late])
    winner = np.lexsort((np.arange(worst.size),complexity.ravel(),air.round(10).ravel(),worst.round(10).ravel()))[0]
    a,b = np.unravel_index(winner,shape)
    return early[a],late[b]


def run(root,pilot):
    data,obs,state0,novel = prev.load(root)
    obs2 = cluster.histories(root,data)[1]
    folder = HERE.parent/"e647"
    centers = pd.read_csv(folder/"centers.csv").query("method=='both'")
    c1,c2 = [centers[centers.minute==m].groupby("cutoff") for m in (45,60)]
    ref = pd.read_csv(folder/"rules.csv",dtype={"early":str,"late":str}).query("method=='both'").set_index("cutoff")
    frame = data.frame
    dates = pd.to_datetime(frame.day)
    cuts = dates.where(frame.stage.eq("fit"),dates[frame.stage.eq("check")].min())
    cuts -= pd.to_timedelta(cuts.dt.weekday,unit="D")
    rules,logs,scores = [],[],[]
    for cut, rows in frame.groupby(cuts).indices.items():
        date = str(cut.date())
        train = np.flatnonzero(frame.stage.eq("fit") & (dates+pd.Timedelta(days=1)<cut))
        assert frame.iloc[train].day.nunique()==ref.loc[date,"train_days"]
        x,has_first = prev.states(obs,c1,date)
        y,has_second = prev.states(obs2.reshape(-1,5),c2,date)
        y = y.reshape(-1,3)
        np.testing.assert_array_equal(x[rows],state0[rows])
        if pilot:
            rows = rows[frame.seed.to_numpy()[rows]==11]
        for width in (3,4):
            early = np.array(list(product(range(width),repeat=4))) if has_first else cluster.EARLY[:1]
            late = cluster.LATE if has_second else cluster.LATE[:1]
            a,b = fit(data,train,x,y,early,late) if len(train) else (early[0],late[0])
            text_a,text_b = "".join(map(str,a)),"".join(map(str,b))
            if width==3:
                assert (ref.loc[date,"early"],ref.loc[date,"late"])==(text_a,text_b)
            first = a[x[rows]]
            active = first<3
            arms = np.full(len(rows),6)
            reached = np.full(len(rows),-1)
            reached[active] = y[rows[active],first[active]]
            arms[active] = 2*first[active]+b[reached[active]]
            rules.append(dict(cutoff=date,width=width,early=text_a,late=text_b))
            logs.append(frame.iloc[rows].assign(row=rows,cutoff=date,width=width,state=x[rows],parent=first,
                                                reached=reached,arm=arms,novel=(arms==6)&novel[rows]))
    log = pd.concat(logs)
    for key,g in log.groupby(policy.KEY+["width"]):
        tag = dict(zip(policy.KEY+["width"],key))
        rows = g.row.to_numpy()
        direct = np.eye(7)[g.arm]
        weights = direct.copy()
        available = (data.y[rows,:,-1]>0) @ np.array([1,2,4])
        for idx in g.groupby([g.day,g.category,available]).indices.values():
            weights[idx] = direct[idx].mean(axis=0)
            np.testing.assert_allclose(weights[idx].sum(axis=0),direct[idx].sum(axis=0))
        for method,w in (("sensor",direct),("matched",weights)):
            scores.extend(cluster.metrics(data,rows,w,tag|dict(method=method)))
    scores = pd.DataFrame(scores)
    prior = pd.read_csv(folder/"metrics.csv").query("method in ('both','matched')").replace({"method":{"both":"sensor"}})
    idx = policy.KEY+["method","end"]
    checked = scores.query("width==3").set_index(idx)
    cols = policy.first.FIELDS+["saving"]
    np.testing.assert_allclose(checked[cols],prior.set_index(idx).loc[checked.index,cols],atol=1e-8)
    seeds = scores.groupby(["width","method","seed","stage"]).half.all().unstack("stage")
    seeds["joint"] = seeds.all(axis=1)
    print(scores.groupby(["width","method","stage","end"]).half.sum().unstack(["stage","end"]))
    print(seeds.groupby(["width","method"]).sum())
    if not pilot:
        for name,records in (("rules",rules),("decisions",log.drop(columns="row")),("metrics",scores),("by_seed",seeds.reset_index())):
            pd.DataFrame(records).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.root,args.pilot)
