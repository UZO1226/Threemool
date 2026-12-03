"""Split one reachable first-decision state by observed influent flow or ammonia load."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e658 import history as hist

cap, fb, policy = hist.cap,hist.fb,hist.policy
FIVE = np.array(list(product(range(4),repeat=5)))


def inlet(root,frame):
    raw = pd.read_pickle(root/"e139/main/prefix108/prepared/data.pkl")["data"]
    result = frame[policy.KEY+policy.ID].copy()
    result[["slot","flow","load"]] = np.nan
    for key,rows in frame.groupby(policy.KEY).indices.items():
        seed,stage,world = key
        with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
            day,member,code,sensors = (f[k] for k in ("day","member","code","sensors"))
        np.testing.assert_array_equal(frame.iloc[rows][policy.ID],pd.DataFrame(dict(day=day,member=member)))
        active = np.flatnonzero(code)
        assert not np.isfinite(sensors[1,code==0]).any()
        slot = 15+6*((code[active]-1)//3)
        stamp = pd.to_datetime(day[active])+pd.to_timedelta(12+15*slot,unit="m")
        archived = raw.loc[stamp,["q_in","inf_s_nh"]].to_numpy()/[1000,50]
        read = sensors[1,active][:,[5,9]]
        np.testing.assert_array_equal(read,archived.astype(np.float32))
        np.testing.assert_array_equal(read,sensors[2,active][:,[5,9]])
        result.loc[rows[active],["slot","flow","load"]] = np.column_stack([slot,read[:,0],read[:,0]*read[:,1]])
    active = result.dropna()
    assert active.groupby(["day","slot"])[["flow","load"]].nunique().max().max()==1
    return result


def median(signal,train,mode):
    u = signal.iloc[train].dropna().drop_duplicates(["day","slot"])
    return float(u[mode].median()) if u.day.nunique()>=2 else np.inf


def grid(data,train,x,y,a,b):
    keys,parts = [],[]
    for key,idx in data.frame.iloc[train].groupby(policy.KEY).indices.items():
        r = train[idx]
        d = data.delta[r].copy()/len(r)
        d[...,0] *= 100/data.neutral[r,:,0].mean(axis=0)
        v = np.zeros((len(a),len(b),2,4))
        for s in range(a.shape[1]):
            use = x[r]==s
            sums = np.zeros((4,len(b),2,4))
            sums[3] = d[use,6].sum(axis=0)
            for p in range(3):
                for k in range(4):
                    sums[p] += d[use & (y[r,p]==k),2*p:2*p+2].sum(axis=0)[b[:,k]]
            v += sums[a[:,s]]
        keys.append(key)
        parts.append(v)
    return keys,np.stack(parts,axis=2)


def candidates(data,train,x,y,above,first,second,ready):
    b = cap.LATE if second else cap.LATE[:1]
    for s in (range(4) if first and ready else [-1]):
        z = np.where((x==s)&above,4,x)
        a = FIVE if s>=0 else (cap.EARLY if first else cap.EARLY[:1])
        keys,v = grid(data,train,z,y,a,b)
        yield s,z,a,b,keys,v


def fit(data,train,x,y,above,first,second,ready):
    if not len(train):
        return -1,cap.EARLY[0],cap.LATE[0]
    best = None
    for s,_,a,b,_,v in candidates(data,train,x,y,above,first,second,ready):
        d = (v-policy.LIMIT)/policy.SCALE
        worst = np.maximum(0,d.max(axis=(2,3,4))).round(10)
        air = d[...,0].max(axis=(2,3)).round(10)
        extra = np.broadcast_to((a[:,4]!=a[:,s])[:,None],worst.shape) if s>=0 else np.zeros(worst.shape,int)
        kind = np.add.outer([len(set(t)) for t in a],[len(set(t)) for t in b])
        i = np.lexsort((np.arange(worst.size),kind.ravel(),extra.ravel(),air.ravel(),worst.ravel()))[0]
        ia,ib = np.unravel_index(i,worst.shape)
        score = worst[ia,ib],air[ia,ib],extra[ia,ib],kind[ia,ib]
        if best is None or score<best:
            best,rule = score,(s,a[ia],b[ib])
    return rule


def bound(data,rows,x,y,above,mode):
    result,ever = {},{}
    frozen_rules = pd.read_csv(HERE.parent/"e656/rules.csv",dtype={"early":str,"late":str}).query("method=='expanded' and cutoff==@cap.CUTOFF").iloc[0]
    for split,z,a,b,keys,v in candidates(data,rows,x,y,above,True,True,True):
        # Audit every cell for one actual split and the old frozen table.
        witness = np.array(list(map(int,frozen_rules.early)))
        rule = np.r_[witness,witness[split]]
        ids = [int("".join(map(str,rule)),4),int(frozen_rules.late,2)]
        for ia,ib in (ids,(57,11)):
            arm = cap.prior.choose(z,y,a[ia],b[ib])
            for j,subset in enumerate(data.frame.iloc[rows].groupby(policy.KEY).indices.values()):
                r = rows[subset]
                delta = data.delta[r,arm[r]].mean(axis=0)
                delta[:,0] *= 100/data.neutral[r,:,0].mean(axis=0)
                np.testing.assert_allclose(delta,v[ia,ib,j],atol=1e-9)
        passed = (v<=policy.LIMIT+1e-9).all(axis=(3,4))
        seeds = sorted({k[0] for k in keys})
        for scope in ("fit","check","both"):
            groups = [[i for i,k in enumerate(keys) if k[0]==seed and scope in (k[1],"both")] for seed in seeds]
            ok = np.stack([passed[:,:,g].all(axis=2) for g in groups],axis=2)
            n = ok.sum(axis=2)
            i,j = np.unravel_index(n.argmax(),n.shape)
            ever.setdefault(scope,np.zeros(len(seeds),bool))
            ever[scope] |= ok.any(axis=(0,1))
            if scope not in result or n[i,j]>result[scope]["common"]:
                result[scope] = dict(mode=mode,scope=scope,common=int(n[i,j]),state=split,early="".join(map(str,a[i])),
                                     late="".join(map(str,b[j])),seeds="|".join(map(str,np.array(seeds)[ok[i,j]])))
    return [value|dict(separate=int(ever[k].sum())) for k,value in result.items()]


def run(root,pilot):
    data,obs,_,novel = fb.prev.load(root)
    later = fb.cluster.histories(root,data)[1]
    frame = data.frame
    signal = inlet(root,frame)
    centers = pd.read_csv(HERE.parent/"e656/centers.csv").query("method=='expanded'")
    centers = [centers[centers.minute==m].groupby("cutoff") for m in (45,60)]
    days = pd.to_datetime(frame.day)
    cuts = days.where(frame.stage.eq("fit"),days[frame.stage.eq("check")].min())
    cuts -= pd.to_timedelta(cuts.dt.weekday,unit="D")
    bounds,rules,logs,metrics = [],[],[],[]
    for cut,rows in frame.groupby(cuts).indices.items():
        date = str(cut.date())
        if pilot and date!=cap.CUTOFF:
            continue
        if pilot:
            rows = rows[frame.seed.to_numpy()[rows]==11]
        x,y,f,s = hist.stages(obs,later,centers,date)
        train = np.flatnonzero(frame.stage.eq("fit")&(days+pd.Timedelta(days=1)<cut))
        for mode in ("flow","load"):
            threshold = median(signal,train,mode)
            above = signal[mode].to_numpy()>threshold
            if date==cap.CUTOFF:
                all_rows = np.flatnonzero(frame.seed==11) if pilot else np.arange(len(frame))
                bounds.extend(bound(data,all_rows,x,y,above,mode))
            split,a,b = fit(data,train,x,y,above,f,s,np.isfinite(threshold))
            z = np.where((x==split)&above,4,x)
            arms = cap.prior.choose(z[rows],y[rows],a,b)
            rules.append(dict(mode=mode,cutoff=date,days=frame.iloc[train].day.nunique(),threshold=threshold,
                              split=split,early="".join(map(str,a)),late="".join(map(str,b))))
            logs.append(signal.iloc[rows].assign(category=frame.category.to_numpy()[rows],row=rows,cutoff=date,mode=mode,
                            state=x[rows],bin=z[rows],arm=arms,novel=(arms==6)&novel[rows]))
    log = pd.concat(logs)
    for key,g in log.groupby(policy.KEY+["mode"]):
        rows = g.row.to_numpy()
        direct = np.eye(7)[g.arm]
        matched = direct.copy()
        flags = (data.y[rows,:,-1]>0)@np.array([1,2,4])
        for group in g.groupby([g.day,g.category,flags]).indices.values():
            matched[group] = direct[group].mean(axis=0)
        for ctl,w in (("policy",direct),("matched",matched)):
            metrics.extend(fb.cluster.metrics(data,rows,w,dict(zip(policy.KEY+["mode"],key))|dict(control=ctl)))
    table = pd.DataFrame(metrics)
    print(pd.DataFrame(bounds).to_string(index=False))
    print(table.groupby(["mode","control","stage","end"]).half.sum().unstack(["stage","end"]))
    if not pilot:
        seeds = table.groupby(["mode","control","seed","stage"]).half.all().unstack("stage")
        seeds["joint"] = seeds.all(axis=1)
        for name,part in (("decisions",log.drop(columns="row")),("metrics",table),("rules",rules),
                          ("by_seed",seeds.reset_index()),("bounds",bounds)):
            pd.DataFrame(part).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.root,args.pilot)
