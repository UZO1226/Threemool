"""Joint three-stage aeration policies using observed daily exceedance history."""
from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e666"))
from first_tables import load, reached, cluster, CUTOFF, policy, ENDS

FIELDS = policy.first.FIELDS
MODES = ("base","recent","clock","history")
BITS = np.array(list(product(range(2),repeat=4)))
EMPTY = (-1,(0,0,0,0),0,0)
ORDER = policy.KEY+policy.ID


@dataclass
class Bank:
    frame: pd.DataFrame
    obs: np.ndarray
    later: np.ndarray
    final: np.ndarray
    base: np.ndarray
    delta: np.ndarray


def build(root):
    inputs = reached.logs()
    frames,obs,later,tail,base,delta = [],[],[],[],[],[]
    for key in inputs[0].groups:
        days,member,code,_,early,off,paths,_,_ = load(root,key,inputs)
        rr = np.arange(len(days))
        t = np.where(code,15+6*((code-1)//3),2)
        before = np.arange(120)<t[:,None]
        n = paths[0,:,:,1]>4
        d = paths[0,:,:,2]>2
        history = ((n & before).sum(axis=1)>(d & before).sum(axis=1))
        recent = n[rr,t-1] & ~d[rr,t-1]
        frames.append(pd.DataFrame(dict(zip(policy.KEY,key))|dict(day=days,member=member,active=code>0,
                                                                    slot=t,recent=recent,history=history)))
        obs.append(early)
        later.append(np.stack([cluster.sensors(paths[a,rr,t-1],paths[a,rr,t]) for a in (0,4,8)],axis=1))
        levels = paths[::2,rr,t+1]
        tail.append((2*(levels[...,1]>3.2)+(levels[...,2]>2)).T)
        zero = np.stack([policy.first.costs(off,end) for end in ENDS],axis=1)
        base.append(zero)
        delta.append(np.stack([np.stack([policy.first.costs(p,end) for end in ENDS],axis=1)-zero for p in paths],axis=1))
    return Bank(pd.concat(frames,ignore_index=True),*(np.concatenate(v) for v in (obs,later,tail,base,delta)))


def label(values,group):
    centers = np.stack([np.fromstring(v,sep="|") for v in group.sort_values("state").center])
    scale = np.fromstring(group.scale.iloc[0],sep="|")
    return np.sum(((values[...,None,:]-centers)/scale)**2,axis=-1).argmin(axis=-1)


def states(b,centers,date,train):
    groups = centers.groups
    ready = all((date,m) in groups for m in (45,60)) and b.frame.iloc[train].day.nunique()>=2
    x,y = np.zeros(len(b.frame),int),np.zeros((len(b.frame),3),int)
    if ready:
        x = label(b.obs,centers.get_group((date,45)))
        y = label(b.later,centers.get_group((date,60)))
    donors = b.frame.iloc[train].query("active")
    clock_cut = float(donors.slot.median()) if len(donors) else -1.
    flags = {"recent":b.frame.recent.to_numpy(),"history":b.frame.history.to_numpy(),"clock":b.frame.slot.to_numpy()>clock_cut}
    return x,y,flags,clock_cut,ready


def variants(b,x,train,flags):
    yield "base",-1,x
    active = b.frame.active.to_numpy()
    dates = b.frame.day.to_numpy()
    for mode,flag in flags.items():
        for state in range(4):
            support = train[(x[train]==state) & active[train]]
            if all(len(np.unique(dates[support[side[support]]]))>=2 for side in (flag,~flag)):
                yield mode,state,np.where((x==state)&flag,4,x)


def grid(b,rows,y):
    groups = {}
    for key,g in b.frame.iloc[rows].groupby(policy.KEY).indices.items():
        r = rows[g]
        unit = b.delta[r].copy()/len(r)
        unit[...,0] *= 100/b.base[r,:,0].mean(axis=0)
        values = []
        for parent in range(3):
            branch = 2*parent+BITS[:,y[r,parent]].T
            end_state = b.final[r[:,None],branch]
            arms = 2*branch[:,:,None]+BITS[:,end_state].transpose(1,2,0)
            values.append(unit[np.arange(len(r))[:,None,None],arms])
        groups[key] = r,np.stack(values,axis=1)
    return groups


def scores(groups,state,early):
    shape = len(early),16,16
    worst,air = np.zeros(shape),np.full(shape,-np.inf)
    feasible = {}
    for (seed,period,world),(r,v) in groups.items():
        total = sum(v[state[r]==j].sum(axis=0)[early[:,j]] for j in range(early.shape[1]))
        norm = (total-policy.LIMIT)/policy.SCALE
        worst = np.maximum(worst,norm.max(axis=(3,4)))
        air = np.maximum(air,norm[...,0].max(axis=3))
        feasible.setdefault((seed,period),np.ones(shape,bool))
        feasible[seed,period] &= (total<=policy.LIMIT+1e-9).all(axis=(3,4))
    return worst.round(10),air.round(10),feasible


def scan(groups,parts,oracle=False):
    winners,quality = {},{}
    for mode,split,state in parts:
        width = 4+int(split>=0)
        early = np.array(list(product(range(3),repeat=width)))
        worst,air,feasible = scores(groups,state,early)
        targets = MODES if mode=="base" else (mode,)
        if oracle:
            seeds = sorted({k[0] for k in feasible})
            for period in ("fit","check","both"):
                passed = np.stack([np.logical_and.reduce([v for (s,stage),v in feasible.items()
                                                         if s==seed and period in (stage,"both")]) for seed in seeds])
                counts = passed.sum(axis=0)
                i,j,k = np.unravel_index(counts.argmax(),counts.shape)
                kept = np.array(seeds)[passed[:,i,j,k]]
                for target in targets:
                    key = target,period
                    if key not in quality or len(kept)>quality[key]:
                        quality[key] = len(kept)
                        winners[key] = (split,early[i],j,k),"|".join(map(str,kept)),len(kept)
        else:
            diversity = np.array([len(set(row)) for row in BITS])
            count = (np.array([len(set(row)) for row in early])[:,None,None]+
                     diversity[None,:,None]+diversity[None,None,:])
            index = np.lexsort((np.arange(worst.size),count.ravel(),air.ravel(),worst.ravel()))[0]
            i,j,k = np.unravel_index(index,worst.shape)
            score = worst[i,j,k],air[i,j,k],width,count[i,j,k]
            for target in targets:
                if target not in quality or score<quality[target]:
                    quality[target] = score
                    winners[target] = split,early[i],j,k
    return winners


def encode(rule):
    split,a,b,c = rule
    return dict(split=split,early="".join(map(str,a)),second=int(b),last=int(c))


def choose(b,r,x,y,flag,rule):
    split,a,second,last = rule
    state = np.where((x[r]==split)&flag[r],4,x[r]) if split>=0 else x[r]
    p = np.array(a)[state]
    branch = 2*p+BITS[second,y[r,p]]
    arm = 2*branch+BITS[last,b.final[r,branch]]
    return state,branch,arm


def metrics(b,log):
    records = []
    for key,g in log.groupby(policy.KEY+["mode"]):
        r = g.row.to_numpy()
        arm = g.arm.to_numpy()
        on = (arm%2).astype(float)
        for _,ix in g.groupby(["day","branch"]).indices.items():
            on[ix] = (arm[ix]%2).mean()
        a = 2*(arm//2)
        matched = (1-on[:,None,None])*b.delta[r,a]+on[:,None,None]*b.delta[r,a+1]
        for control,effect in (("policy",b.delta[r,arm]),("matched",matched)):
            for j,end in enumerate(ENDS):
                d = effect.mean(axis=0)[j]
                saved = -100*d[0]/b.base[r,j,0].mean()
                passed = saved>=.5-1e-9 and (d[1:]<=policy.LIMIT[1:]+1e-9).all()
                records.append(dict(zip(policy.KEY+["mode"],key))|dict(end=end,control=control,
                               saving=saved,half=passed)|dict(zip(FIELDS,d)))
    return pd.DataFrame(records)


def run(root,pilot):
    b = build(root)
    centers = pd.read_csv(HERE.parent/"e656/centers.csv").query("method=='expanded'").groupby(["cutoff","minute"])
    dates = pd.to_datetime(b.frame.day)
    cuts = dates.where(b.frame.stage=="fit",dates[b.frame.stage=="check"].min()).dt.to_period("W-SUN").dt.start_time
    rules,logs,bounds = [],[],[]
    for cut,r in b.frame.groupby(cuts).indices.items():
        date = str(cut.date())
        if pilot and date!=CUTOFF:
            continue
        if pilot:
            r = r[b.frame.seed.to_numpy()[r]==11]
        train = np.flatnonzero(b.frame.stage.eq("fit")&(dates+pd.Timedelta(days=1)<cut))
        x,y,flags,clock,ready = states(b,centers,date,train)
        parts = list(variants(b,x,train,flags))
        solved = scan(grid(b,train,y),parts) if ready else dict.fromkeys(MODES,EMPTY)
        for mode,rule in solved.items():
            flag = flags.get(mode,np.zeros(len(x),bool))
            state,branch,arm = choose(b,r,x,y,flag,rule)
            rules.append(dict(cutoff=date,mode=mode,train_days=b.frame.iloc[train].day.nunique(),clock=clock)|encode(rule))
            logs.append(b.frame.iloc[r].assign(row=r,cutoff=date,mode=mode,state=state,branch=branch,arm=arm))
        if date==CUTOFF:
            rr = np.flatnonzero(b.frame.seed==11) if pilot else np.arange(len(x))
            for (mode,period),(rule,seeds,n) in scan(grid(b,rr,y),parts,oracle=True).items():
                bounds.append(dict(mode=mode,period=period,seeds=seeds,common=n)|encode(rule))
    log = pd.concat(logs)
    table = metrics(b,log)
    print(table.groupby(["mode","control","stage","end"]).half.sum().unstack(["stage","end"]),flush=True)
    print(pd.DataFrame(bounds).pivot(index="mode",columns="period",values="common"),flush=True)
    if not pilot:
        seeds = table.groupby(["mode","control","seed","stage"]).half.all().unstack("stage")
        seeds["both"] = seeds.all(axis=1)
        for name,rows in (("rules",rules),("decisions",log.drop(columns="row")),("bounds",bounds),
                          ("metrics",table),("by_seed",seeds.reset_index())):
            pd.DataFrame(rows).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    run(a.root,a.pilot)
