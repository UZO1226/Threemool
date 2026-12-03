"""Fit a second-stage sensor table conditional on the actually commanded first rank."""
from argparse import ArgumentParser
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e657 import capacity as cap

fb,policy = cap.fb,cap.policy


def stages(obs,later,centers,date):
    x,first = fb.prev.states(obs,centers[0],date)
    y,second = fb.prev.states(later.reshape(-1,5),centers[1],date)
    return x,y.reshape(-1,3),first,second


def base_sums(data, rows, x, y):
    keys,parts = [],[]
    for key,group in data.frame.iloc[rows].groupby(policy.KEY).indices.items():
        at = rows[group]
        delta = data.delta[at].copy()/len(at)
        delta[...,0] *= 100/data.neutral[at,:,0].mean(axis=0)
        cost = np.zeros((4,4,16,2,4))
        for state in range(4):
            active = x[at]==state
            for p in range(3):
                for s in range(4):
                    summ = delta[active & (y[at,p]==s),2*p:2*p+2].sum(axis=0)
                    cost[state,p] += summ[cap.LATE[:,s]]
            cost[state,3] = delta[active,6].sum(axis=0)
        parts.append(cost)
        keys.append(key)
    return keys,np.stack(parts,axis=3)


@lru_cache(maxsize=16)
def variants(parents,ready):
    arr = np.array(list(product(range(16 if ready else 1),repeat=len(parents))),int)
    ids = np.zeros((len(arr),3),int)
    ids[:,list(parents)] = arr
    distinct = np.array([len(set(v)) for v in arr])
    variable = ((arr!=0)&(arr!=15)).sum(axis=1)
    return ids,distinct,variable


def batches(totals,first,second):
    for a in cap.EARLY if first else cap.EARLY[:1]:
        parents = tuple(sorted(set(a)-{3}))
        ids,distinct,variable = variants(parents,second)
        group = totals[np.arange(4),a]
        values = np.broadcast_to(group[a==3,0].sum(axis=0),(len(ids),*group.shape[2:])).copy()
        for p in parents:
            values += group[a==p].sum(axis=0)[ids[:,p]]
        yield a,ids,values,distinct,variable+len(set(a))


def fit(data,train,x,y,first,second):
    default = cap.EARLY[0],np.zeros(3,int)
    if not len(train):
        return default
    _,parts = base_sums(data,train,x,y)
    best = None
    for a,ids,values,distinct,complexity in batches(parts,first,second):
        norm = (values-policy.LIMIT)/policy.SCALE
        worst = np.maximum(0,norm.max(axis=(1,2,3))).round(10)
        air = norm[...,0].max(axis=(1,2)).round(10)
        i = np.lexsort((np.arange(len(ids)),complexity,distinct,air,worst))[0]
        score = (worst[i],air[i],distinct[i],complexity[i])
        if best is None or score<best:
            best = score
            solution = a,ids[i]
    return solution


def act(x,y,a,ids):
    parent = a[x]
    rank = np.minimum(parent,2)
    state = y[np.arange(len(rank)),rank]
    return np.where(parent==3,6,2*parent+cap.LATE[ids[rank],state])


def capacity(data,rows,x,y,pilot):
    keys,parts = base_sums(data,rows,x,y)
    baseline = []
    for key,group in data.frame.iloc[rows].groupby(policy.KEY).indices.items():
        at = rows[group]
        d = data.delta[at].copy()
        d[...,0] *= 100/data.neutral[at,:,0].mean(axis=0)
        baseline.append(cap.scores(x[at],y[at],d))
    baseline = np.stack(baseline,axis=1)
    seeds = sorted({k[0] for k in keys})
    counts,witness,checked = {},{},0
    for a,ids,values,_,_ in batches(parts,True,True):
        used = sorted(set(a)-{3})
        common = (ids[:,used]==ids[:,used[:1]]).all(axis=1) if used else np.ones(len(ids),bool)
        late_ix = ids[common,used[0]] if used else np.array([0])
        early_ix = np.flatnonzero((cap.EARLY==a).all(axis=1))[0]
        np.testing.assert_allclose(values[common],baseline[16*early_ix+late_ix],atol=1e-9)
        passed = (values<=policy.LIMIT+1e-9).all(axis=(2,3))
        for scope in ("fit","check","both"):
            cols = [[i for i,k in enumerate(keys) if k[0]==s and scope in (k[1],"both")] for s in seeds]
            ok = np.stack([passed[:,c].all(axis=1) for c in cols],axis=1)
            if scope not in counts:
                counts[scope] = np.zeros(len(seeds),int)
            counts[scope] += ok.sum(axis=0)
            successes = ok.sum(axis=1)
            i = successes.argmax()
            if scope not in witness or successes[i]>witness[scope]["common"]:
                witness[scope] = dict(scope=scope,common=int(successes[i]),first="".join(map(str,a)),
                                      late_ids="|".join(map(str,ids[i])),seeds="|".join(map(str,np.array(seeds)[ok[i]])))
        checked += len(ids)
    result = [r|dict(separate=int((counts[scope]>0).sum()),tables=checked) for scope,r in witness.items()]
    print(pd.DataFrame(result).to_string(index=False))
    if not pilot:
        pd.DataFrame(result).to_csv(HERE/"bounds.csv",index=False)
        pd.DataFrame([dict(scope=sc,seed=s,tables=n) for sc,v in counts.items() for s,n in zip(seeds,v)]).to_csv(HERE/"counts.csv",index=False)


def run(root,pilot):
    data,obs,_,novel = fb.prev.load(root)
    later = fb.cluster.histories(root,data)[1]
    base = pd.read_csv(HERE.parent/"e656/centers.csv").query("method=='expanded'")
    centers = [base[base.minute==m].groupby("cutoff") for m in (45,60)]
    frame = data.frame
    days = pd.to_datetime(frame.day)
    cuts = days.where(frame.stage.eq("fit"),days[frame.stage.eq("check")].min())
    cuts -= pd.to_timedelta(cuts.dt.weekday,unit="D")
    x,y,_,_ = stages(obs,later,centers,cap.CUTOFF)
    rows = np.flatnonzero(frame.seed==11) if pilot else np.arange(len(frame))
    capacity(data,rows,x,y,pilot)
    rules,logs,scores = [],[],[]
    for cut,rows in frame.groupby(cuts).indices.items():
        date = str(cut.date())
        if pilot and date!=cap.CUTOFF:
            continue
        if pilot:
            rows = rows[frame.seed.to_numpy()[rows]==11]
        train = np.flatnonzero(frame.stage.eq("fit") & (days+pd.Timedelta(days=1)<cut))
        x,y,f,s = stages(obs,later,centers,date)
        a,ids = fit(data,train,x,y,f,s)
        arms = act(x[rows],y[rows],a,ids)
        rules.append(dict(cutoff=date,train_days=frame.iloc[train].day.nunique(),first="".join(map(str,a)),late_ids="|".join(map(str,ids))))
        logs.append(frame.iloc[rows].assign(row=rows,cutoff=date,parent=a[x[rows]],arm=arms,novel=(arms==6)&novel[rows]))
    log = pd.concat(logs)
    for key,g in log.groupby(policy.KEY):
        rows = g.row.to_numpy()
        direct = np.eye(7)[g.arm]
        matched = direct.copy()
        available = (data.y[rows,:,-1]>0)@np.array([1,2,4])
        for group in g.groupby([g.day,g.category,available]).indices.values():
            matched[group] = direct[group].mean(axis=0)
        for mode,w in (("policy",direct),("matched",matched)):
            scores.extend(fb.cluster.metrics(data,rows,w,dict(zip(policy.KEY,key))|dict(mode=mode)))
    table = pd.DataFrame(scores)
    print(table.groupby(["mode","stage","end"]).half.sum().unstack(["stage","end"]))
    if not pilot:
        seeds = table.groupby(["mode","seed","stage"]).half.all().unstack("stage")
        seeds["joint"] = seeds.all(axis=1)
        for name,part in (("decisions",log.drop(columns="row")),("metrics",table),("rules",rules),("by_seed",seeds.reset_index())):
            pd.DataFrame(part).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.root,args.pilot)
