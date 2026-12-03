"""Joint policy search with an outcome-selected inlet decision tree."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e658 import history as prev

cap,fb,policy = prev.cap,prev.fb,prev.policy
EMPTY = (-1,0.0)


def route(obs,tree):
    def right(node):
        f,t = node
        return (obs[:,f]>t) if f>=0 else np.zeros(len(obs),bool)
    return np.where(right(tree[0]),2+right(tree[2]).astype(int),right(tree[1]).astype(int))


def splits(obs,days,eligible):
    yield EMPTY
    if len(np.unique(days[eligible]))<2:
        return
    for f in range(obs.shape[1]):
        cut = float(np.median(obs[eligible,f]))
        right = obs[:,f]>cut
        if all(len(np.unique(days[eligible & side]))>=2 for side in (right,~right)):
            yield f,cut


def trees(obs,days,active,train):
    mask = active & np.isin(np.arange(len(obs)),train)
    yield (EMPTY,EMPTY,EMPTY)
    for root in splits(obs,days,mask):
        if root==EMPTY:
            continue
        right = obs[:,root[0]]>root[1]
        for left,high in product(splits(obs,days,mask & ~right),splits(obs,days,mask & right)):
            yield root,left,high


def grid(data,rows,y):
    keys,values = [],[]
    for key,group in data.frame.iloc[rows].groupby(policy.KEY).indices.items():
        r = rows[group]
        d = data.delta[r].copy()/len(r)
        d[...,0] *= 100/data.neutral[r,:,0].mean(axis=0)
        v = np.empty((len(r),4,16,2,4))
        for p in range(3):
            v[:,p] = d[np.arange(len(r))[:,None],2*p+cap.LATE[:,y[r,p]].T]
        v[:,3] = d[:,6,None]
        keys.append(key)
        values.append((r,v))
    return keys,values


def possibilities(sets,obs,candidates):
    for tree in candidates:
        state = route(obs,tree)
        leaves = [0]
        if tree[1]!=EMPTY:
            leaves.append(1)
        if tree[0]!=EMPTY:
            leaves.append(2)
            if tree[2]!=EMPTY:
                leaves.append(3)
        a = np.zeros((4**len(leaves),4),int)
        a[:,leaves] = np.array(list(product(range(4),repeat=len(leaves))))
        vals = 0
        for leaf in leaves:
            bucket = np.stack([v[state[r]==leaf].sum(axis=0) for r,v in sets],axis=2)
            vals = vals+bucket[a[:,leaf]]
        yield tree,a,vals,len(leaves)


def search(data,train,obs,y,candidates,frozen,late_ready):
    basic = (EMPTY,)*3,np.zeros(4,int),0
    if not len(train):
        return dict(joint=basic,fixed=basic)
    keys,tensors = grid(data,train,y)
    winners,rank = {},{}
    for tree,a,vals,n in possibilities(tensors,obs,candidates):
        norm = (vals-policy.LIMIT)/policy.SCALE
        worst = np.maximum(0,norm.max(axis=(2,3,4))).round(10)
        air = norm[...,0].max(axis=(2,3)).round(10)
        leaves = [0]+([1] if tree[1]!=EMPTY else [])+([2] if tree[0]!=EMPTY else [])+([3] if tree[2]!=EMPTY else [])
        kind = np.add.outer([len(set(row[leaves])) for row in a],[len(set(t)) for t in cap.LATE])
        for mode,allowed in (("joint",np.arange(16) if late_ready else np.array([0])),("fixed",np.array([frozen]))):
            w,q,k = (v[:,allowed] for v in (worst,air,kind))
            best = np.lexsort((np.arange(w.size),k.ravel(),q.ravel(),w.ravel()))[0]
            i,j = np.unravel_index(best,w.shape)
            score = (w[i,j],q[i,j],n,k[i,j])
            if mode not in rank or score<rank[mode]:
                rank[mode],winners[mode] = score,(tree,a[i],allowed[j])
    return winners


def encode(tree,a,b):
    return dict(tree=json.dumps(tree,separators=(",",":")),early="".join(map(str,a)),late=int(b))


def bounds(data,rows,obs,y,candidates):
    keys,tensors = grid(data,rows,y)
    seeds = sorted({k[0] for k in keys})
    records,ever = {},{}
    for tree,a,vals,_ in possibilities(tensors,obs,candidates):
        passed = (vals<=policy.LIMIT+1e-9).all(axis=(3,4))
        for scope in ("fit","check","both"):
            cols = [[i for i,k in enumerate(keys) if k[0]==s and scope in (k[1],"both")] for s in seeds]
            ok = np.stack([passed[:,:,c].all(axis=2) for c in cols],axis=2)
            n = ok.sum(axis=2)
            i,j = np.unravel_index(n.argmax(),n.shape)
            ever.setdefault(scope,np.zeros(len(seeds),bool))
            ever[scope] |= ok.any(axis=(0,1))
            if scope not in records or n[i,j]>records[scope]["common"]:
                records[scope] = dict(scope=scope,common=int(n[i,j]),seeds="|".join(map(str,np.array(seeds)[ok[i,j]])),
                                     **encode(tree,a[i],j))
    return [r|dict(separate=int(ever[scope].sum())) for scope,r in records.items()]


def run(root,pilot,*,additional=None,output=HERE):
    data,obs,_,novel = fb.prev.load(root)
    if additional is not None:
        aligned = additional.loc[pd.MultiIndex.from_frame(data.frame[policy.KEY+policy.ID])]
        obs = np.column_stack((obs,aligned.to_numpy()))
    later = fb.cluster.histories(root,data)[1]
    frame = data.frame
    code = pd.read_csv(HERE.parent/"e659/decisions.csv").query("mode=='flow'").set_index(policy.KEY+policy.ID)
    active = code.loc[pd.MultiIndex.from_frame(frame[policy.KEY+policy.ID]),"slot"].notna().to_numpy()
    days = pd.to_datetime(frame.day)
    cuts = days.where(frame.stage.eq("fit"),days[frame.stage.eq("check")].min())
    cuts -= pd.to_timedelta(cuts.dt.weekday,unit="D")
    folder = HERE.parent/"e656"
    centers = pd.read_csv(folder/"centers.csv").query("method=='expanded' and minute==60").groupby("cutoff")
    frozen = pd.read_csv(folder/"rules.csv",dtype={"late":str}).query("method=='expanded'").set_index("cutoff")
    logs,rules,summary = [],[],[]
    for cut,rows in frame.groupby(cuts).indices.items():
        date = str(cut.date())
        if pilot and date!=cap.CUTOFF:
            continue
        if pilot:
            rows = rows[frame.seed.to_numpy()[rows]==11]
        train = np.flatnonzero(frame.stage.eq("fit")&(days+pd.Timedelta(days=1)<cut))
        y,ready = fb.prev.states(later.reshape(-1,5),centers,date)
        y = y.reshape(-1,3)
        candidates = list(trees(obs,frame.day.to_numpy(),active,train))
        if date==cap.CUTOFF:
            use = np.flatnonzero(frame.seed==11) if pilot else np.arange(len(frame))
            ceiling = bounds(data,use,obs,y,candidates)
        solved = search(data,train,obs,y,candidates,int(frozen.loc[date,"late"],2),ready)
        for mode,(tree,a,b) in solved.items():
            state = route(obs[rows],tree)
            arms = cap.prior.choose(state,y[rows],a,cap.LATE[b])
            rules.append(dict(mode=mode,cutoff=date,train_days=frame.iloc[train].day.nunique(),trees=len(candidates),**encode(tree,a,b)))
            logs.append(frame.iloc[rows].assign(row=rows,cutoff=date,mode=mode,leaf=state,arm=arms,novel=(arms==6)&novel[rows]))
    log = pd.concat(logs)
    for key,g in log.groupby(policy.KEY+["mode"]):
        rows = g.row.to_numpy()
        direct = np.eye(7)[g.arm]
        matched = direct.copy()
        flags = (data.y[rows,:,-1]>0)@np.array([1,2,4])
        for group in g.groupby([g.day,g.category,flags]).indices.values():
            matched[group] = direct[group].mean(axis=0)
        for ctl,w in (("policy",direct),("matched",matched)):
            summary.extend(fb.cluster.metrics(data,rows,w,dict(zip(policy.KEY+["mode"],key))|dict(control=ctl)))
    table = pd.DataFrame(summary)
    print(pd.DataFrame(ceiling).to_string(index=False))
    print(table.groupby(["mode","control","stage","end"]).half.sum().unstack(["stage","end"]))
    if not pilot:
        seeds = table.groupby(["mode","control","seed","stage"]).half.all().unstack("stage")
        seeds["joint"] = seeds.all(axis=1)
        for name,items in (("rules",rules),("decisions",log.drop(columns="row")),("bounds",ceiling),("metrics",table),("by_seed",seeds.reset_index())):
            pd.DataFrame(items).to_csv(output/f"{name}.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.root,args.pilot)
