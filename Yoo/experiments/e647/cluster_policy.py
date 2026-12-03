"""Fit two chronological decision tables over water quality and delivered aeration."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e645 import response

policy = response.policy
FEATURES = {"level":[0,1,2], "change":[0,3,4], "both":[0,1,2,3,4]}
EARLY, LATE = response.EARLY, response.LATE


def sensors(before,now):
    volume = np.round(.25*now[...,0:1])
    return np.concatenate((volume,np.round(now[...,1:],2),np.round(now[...,1:]-before[...,1:],2)),axis=-1)


def histories(root,data):
    menus = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    early,later = np.empty((len(data.frame),5)),np.empty((len(data.frame),3,5))
    for key,rows in data.frame.groupby(policy.KEY).indices.items():
        day,member,code,_,p,tr = policy.plant.load(root,key,menus)
        np.testing.assert_array_equal(day,data.frame.day.to_numpy()[rows])
        np.testing.assert_array_equal(member,data.frame.member.to_numpy()[rows])
        r = np.arange(len(day))
        t = np.where(code,15+6*((code-1)//3),2)
        early[rows] = sensors(p[0,r,t-2],p[0,r,t-1])
        for j in range(3):
            current = p[j,r,t]
            np.testing.assert_array_equal(p[j,r,t-2],p[0,r,t-2])
            np.testing.assert_array_equal(p[j,r,t-1],p[0,r,t-1])
            for child in tr[2*j:2*j+2]:
                np.testing.assert_array_equal(current,child[r,t])
            later[rows,j] = sensors(p[j,r,t-1],current)
    return early,later


def classify(values,used,days):
    shape = values.shape[:-1]
    sample = values[used]
    if len(np.unique(days[used]))<2 or len(np.unique(sample,axis=0))<4:
        return np.zeros(shape,int),[]
    scale = np.maximum(sample.std(axis=0),np.array([1.]+[.01]*(values.shape[-1]-1)))
    location = sample.mean(axis=0)
    normalized = (values-location)/scale
    km = KMeans(4,n_init=10,random_state=0,tol=0,max_iter=1000).fit(normalized[used])
    centers = km.cluster_centers_
    labels = ((normalized[...,None,:]-centers)**2).sum(axis=-1).argmin(axis=-1)
    np.testing.assert_array_equal(km.labels_,labels[used])
    info = []
    for i,center in enumerate(centers):
        here = used & (labels==i)
        info.append(dict(state=i,days=int(np.unique(days[here]).size),paths=int(here.sum()),
                         center="|".join(map(str,center*scale+location)),scale="|".join(map(str,scale))))
    return labels,info


def fit(data,train,x,y,early_active,late_active):
    early = EARLY if early_active else EARLY[:1]
    late = LATE if late_active else LATE[:1]
    if not len(train):
        return early[0],late[0]
    score = []
    for group in data.frame.iloc[train].groupby(policy.KEY).indices.values():
        rows = train[group]
        total = np.zeros((len(early),len(late),2,4))
        for state in range(4):
            sums = np.zeros((3,len(late),2,4))
            for parent in range(3):
                for reached in range(4):
                    take = rows[(x[rows]==state) & (y[rows,parent]==reached)]
                    branches = data.delta[take,2*parent:2*parent+2].sum(axis=0)
                    sums[parent] += branches[late[:,reached]]
            total += sums[early[:,state]]
        total /= len(rows)
        total[...,0] *= 100/data.neutral[rows,:,0].mean(axis=0)
        score.append((total-policy.LIMIT)/policy.SCALE)
    deviations = np.stack(score)
    water_air = deviations.max(axis=(0,3,4)).clip(min=0).round(10)
    air = deviations[...,0].max(axis=(0,3)).round(10)
    simplicity = np.add.outer([len(set(r)) for r in early],[len(set(r)) for r in late])
    rank = np.lexsort((np.arange(water_air.size),simplicity.ravel(),air.ravel(),water_air.ravel()))[0]
    a,b = np.unravel_index(rank,water_air.shape)
    return early[a],late[b]


def metrics(data,rows,weights,tag):
    vals = (weights[:,:,None,None]*data.delta[rows]).sum(axis=1).mean(axis=0)
    reports = []
    for i,end in enumerate(policy.first.ENDS):
        saving = -100*vals[i,0]/data.neutral[rows,i,0].mean()
        passed = saving>=.5-1e-9 and (vals[i,1:]<=policy.LIMIT[1:]+1e-9).all()
        reports.append(tag|dict(end=end,saving=saving,half=passed)|dict(zip(policy.first.FIELDS,vals[i])))
    return reports


def run(root,pilot):
    data = policy.load(root)
    frame = data.frame
    early,later = histories(root,data)
    dates = pd.to_datetime(frame.day)
    cutoff = dates.where(frame.stage=="fit",dates[frame.stage=="check"].min())
    cutoff -= pd.to_timedelta(cutoff.dt.weekday,unit="D")
    day = frame.day.to_numpy()
    later_days = np.broadcast_to(day[:,None],later.shape[:2])
    all_logs,summary,rules,centers = [],[],[],[]
    for when,indices in frame.groupby(cutoff).indices.items():
        train_mask = (frame.stage=="fit").to_numpy() & (dates+pd.Timedelta(days=1)<when).to_numpy()
        train = np.flatnonzero(train_mask)
        assert (dates.iloc[indices]>=when).all()
        rows = indices[frame.seed.to_numpy()[indices]==11] if pilot else indices
        for method,fields in FEATURES.items():
            tags = dict(method=method,cutoff=str(when.date()),train_days=len(np.unique(day[train])))
            x,cx = classify(early[:,fields],train_mask & data.unique[:,1],day)
            y,cy = classify(later[:,:,fields],train_mask[:,None] & data.unique & (data.y[:,:,-1]>0),later_days)
            for stage,items in ((45,cx),(60,cy)):
                centers.extend(tags|dict(minute=stage)|rec for rec in items)
            a,b = fit(data,train,x,y,bool(cx),bool(cy))
            rules.append(tags|dict(early="".join(map(str,a)),late="".join(map(str,b))))
            p = a[x[rows]]
            state = y[rows,p]
            log = frame.iloc[rows].copy()
            log = log.assign(row=rows,method=method,cutoff=tags["cutoff"],early_state=x[rows],
                             late_state=state,parent=p,bit=b[state])
            all_logs.append(log)
    logs = pd.concat(all_logs)
    for key,g in logs.groupby(policy.KEY+["method"]):
        rows = g.row.to_numpy()
        arms = 2*g.parent.to_numpy()+g.bit.to_numpy()
        weights = np.eye(6)[arms]
        tag = dict(zip(policy.KEY+["method"],key))
        summary.extend(metrics(data,rows,weights,tag))
        if key[-1]=="both":
            splits = (data.y[rows,:,-1]>0) @ np.array([1,2,4])
            matched = weights.copy()
            for group in g.groupby([g.day,g.category,splits]).indices.values():
                matched[group] = weights[group].mean(axis=0)
                np.testing.assert_allclose(matched[group].sum(axis=0),weights[group].sum(axis=0),atol=1e-12)
            summary.extend(metrics(data,rows,matched,tag|dict(method="matched")))
    prior = pd.read_csv(policy.HERE/"metrics.csv").query("width==2 and method=='sensor'").drop(columns="width")
    if pilot:
        prior = prior.query("seed==11")
    table = pd.concat((pd.DataFrame(summary),prior.assign(method="e643_binary")),ignore_index=True)
    seeds = table.groupby(["method","seed","stage"]).half.all().unstack("stage")
    seeds["joint"] = seeds.all(axis=1)
    print(table.groupby(["method","stage","end"]).half.sum().unstack(["stage","end"]))
    print(seeds.groupby("method").sum())
    if not pilot:
        for name,values in (("decisions",logs.drop(columns="row")),("centers",centers),("rules",rules),
                            ("metrics",table),("by_seed",seeds.reset_index())):
            pd.DataFrame(values).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.root,args.pilot)
