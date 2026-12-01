"""Match logged reallocations to stable shares and replay both observed paths."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e30"))
from darrow_env import Dynamics, EXO, STATE, ZONES

ROOT = Path("/home/jio/fcsrl_src/results")
FOLDS = {n: ROOT / f"e139/main/prefix{n}/prepared" for n in (108, 148)}
FOLDS[188] = ROOT / "e63/prepared"
FEATURES = ["do1", "do2", "do3", "nh4", "s_do1", "s_do2", "s_do3", "s_nh4",
            "q_in", "temp", "prev_air", "share3", "share4", "share5"]


def windows(frame):
    z = frame[ZONES].to_numpy(float)
    total = z.sum(axis=1)
    shares = np.divide(z, total[:, None], where=total[:, None] > 0, out=np.zeros_like(z))
    slot = frame.groupby(frame.index.date).cumcount().to_numpy()
    idx = np.flatnonzero((slot >= 4) & (slot + 4 < 96))
    t0, t1 = total[idx-1], total[idx]
    share = shares[idx] - shares[idx-1]
    flow = z[idx] - z[idx-1]
    rec = share.argmax(axis=1)
    don = share.argmin(axis=1)
    row = np.arange(len(idx))
    near = (t0 > 0) & (t1 > 0) & (abs(t1 - t0) <= np.minimum(100., .05*t0))
    measurable = (rec >= 2) & (don >= 2)

    def moved(pp, m3h):
        return (near & (share[row,rec] >= pp) & (share[row,don] <= -pp)
                & (flow[row,rec] >= m3h) & (flow[row,don] <= -m3h))

    out = frame.iloc[idx][["do1","do2","do3","nh4","q_in","temp"]].reset_index(drop=True)
    for col in ("do1","do2","do3","nh4"):
        out["s_"+col] = out[col] - frame[col].to_numpy()[idx-1]
    for j in range(2,5):
        out[f"share{j+1}"] = shares[idx-1,j]
    out["prev_air"] = t0
    out["idx"], out["slot"], out["day"] = idx, slot[idx], np.asarray(frame.index.strftime("%Y-%m-%d"))[idx]
    out["rec"], out["don"] = rec, don
    out["near"], out["move"], out["weak"] = near, moved(.02,50), moved(.01,25)
    out["eligible"] = out.move & measurable
    out["weak_measured"] = out.weak & measurable
    out["stable"] = near & (np.abs(share).max(axis=1) <= .005)
    out["measured"] = measurable
    return out


def match(w, scale):
    x = w[FEATURES].to_numpy() / scale
    days, slots = w.day.to_numpy(), w.slot.to_numpy()
    blocks = np.unique(days, return_inverse=True)[1] // 10
    stable = w.stable.to_numpy()
    edges = []
    for a in w.index[w.eligible]:
        b = np.flatnonzero(stable & (blocks == blocks[a]) & (days != days[a]) & (abs(slots-slots[a])<=8))
        diff = x[b] - x[a]
        dist = np.sqrt(np.mean(diff**2,axis=1))
        ok = (dist <= .75) & (abs(diff).max(axis=1) <= 1.5)
        edges.extend((r,a,j) for r,j in zip(dist[ok],b[ok]))
    taken = set()
    pairs = []
    for r,a,b in sorted(edges):
        ia,ib = w.idx[a],w.idx[b]
        if ia in taken or ib in taken:
            continue
        for i in (ia,ib):
            taken.update(range(i-3,i+4))
        pairs.append((a,b,r))
    return pd.DataFrame(pairs,columns=["a","b","distance"]).astype({"a":int,"b":int}),len(edges)


def predictions(f, idx, path):
    state = f[STATE].to_numpy()
    exo = f[EXO].to_numpy()
    zones = f[ZONES].to_numpy()
    dyn = Dynamics(path)
    prev = zones[idx-1]
    s = np.repeat(state[idx],dyn.n_members,axis=0)
    members = np.tile(np.arange(dyn.n_members),len(idx))
    result = {}
    for k in range(4):
        z = zones[idx+k]
        s = dyn.step(s, np.repeat(exo[idx+k],dyn.n_members,axis=0),
                     np.repeat(z,dyn.n_members,axis=0), np.repeat(prev,dyn.n_members,axis=0), members)
        prev = z
        if k in (0,3):
            result[k+1] = s.reshape(len(idx),dyn.n_members,-1).mean(axis=1) - state[idx]
    return result


def effects(delta, rec, don):
    row = np.arange(len(delta))
    return np.column_stack((delta[row,rec] - delta[row,don], delta[:,0]))


def diagnose(prefix):
    folder = FOLDS[prefix]
    data = pd.read_pickle(folder/"data.pkl")
    train, days = data["days"]["train"], data["days"]["val"]
    assert len(train)==prefix and len(days)==40 and max(train)<min(days)
    def subset(dates):
        f = data["data"].loc[dates[0]:dates[-1]]
        assert sorted(set(f.index.strftime("%Y-%m-%d"))) == list(dates)
        assert len(f)==96*len(dates) and (np.diff(f.index.asi8)==900_000_000_000).all()
        return f
    tw = windows(subset(train))
    scale = tw[FEATURES].std(ddof=0).to_numpy()
    assert np.isfinite(scale).all() and (scale>0).all()
    f = subset(days)
    w = windows(f)
    pairs,edges = match(w,scale)
    a,b = pairs.a.to_numpy(),pairs.b.to_numpy()
    ev = w.index[w.eligible].to_numpy()
    assert not (w.eligible & w.stable).any()
    counts = w.loc[a,"day"].value_counts()
    flow = dict(prefix=prefix,windows=len(w),near=w.near.sum(),moves=w.move.sum(),eligible=len(ev),
                event_days=w.loc[ev,"day"].nunique(),weak_measured=w.weak_measured.sum(),
                stable=w.stable.sum(),edges=edges,pairs=len(a),days=len(counts),
                largest_day=int(counts.max()) if len(counts) else 0)
    pre = w.loc[ev,FEATURES].mean().to_numpy() - w.loc[w.stable,FEATURES].mean().to_numpy()
    post = (w.loc[a,FEATURES].to_numpy()-w.loc[b,FEATURES].to_numpy()).mean(axis=0) if len(a) else np.full(len(scale),np.nan)
    balance = pd.DataFrame(dict(prefix=prefix,feature=FEATURES,before=pre/scale,after=post/scale))
    pair_rows = pairs.assign(prefix=prefix, event=f.index[w.idx[a]], control=f.index[w.idx[b]],
                             recipient=w.rec.to_numpy()[a]+1,donor=w.don.to_numpy()[a]+1)
    log = w.assign(timestamp=f.index[w.idx],prefix=prefix)
    samples = []
    pos = np.unique(np.r_[w.idx.to_numpy()[ev],w.idx.to_numpy()[b]])
    if len(pos):
        state = f[STATE].to_numpy()
        lookup = {i:j for j,i in enumerate(pos)}
        methods = {"measured": {h:state[pos+h]-state[pos] for h in (1,4)},
                   "trend": {h:h*(state[pos]-state[pos-1]) for h in (1,4)},
                   "hold": {h:np.zeros_like(state[pos]) for h in (1,4)}}
        models = {"prefix_gbm":folder/"surrogate.pkl"} if prefix!=188 else {
            "corrected":folder/"surrogate.pkl","common":ROOT/"e50/prepared/surrogate.pkl"}
        for name,path in models.items():
            methods[name] = predictions(f,pos,path)
        for scope, left, right in (("event",ev,None),("paired",a,b)):
            if not len(left):
                continue
            ix = [lookup[i] for i in w.idx[left]]
            iy = [lookup[i] for i in w.idx[right]] if right is not None else None
            rec,don = w.rec.to_numpy()[left],w.don.to_numpy()[left]
            for h in (1,4):
                rows = pd.DataFrame(dict(prefix=prefix, scope=scope, minutes=h*15,
                    event=f.index[w.idx[left]],day=w.day.to_numpy()[left],
                    half=np.where(w.day.to_numpy()[left] <= days[19],"first","last")))
                for name,hs in methods.items():
                    v = effects(hs[h][ix],rec,don)
                    if iy is not None:
                        v -= effects(hs[h][iy],rec,don)
                    rows[name+"_do"],rows[name+"_nh4"] = v.T
                samples.append(rows)
    return flow,balance,pair_rows,log,pd.concat(samples,ignore_index=True) if samples else pd.DataFrame()


def summarize(rows):
    records = []
    for (prefix,scope,h),frame in rows.groupby(["prefix","scope","minutes"]):
        for half,f in (("all",frame),*frame.groupby("half")):
            for variable in ("do","nh4"):
                actual = f["measured_"+variable]
                for name in ("prefix_gbm","corrected","common","trend","hold"):
                    col = name+"_"+variable
                    if col not in f or f[col].isna().all():
                        continue
                    pred = f[col]
                    daily = lambda x: x.groupby(f.day).mean().mean()
                    valid = actual.abs()>1e-12
                    hits = (np.sign(pred.where(pred.abs()>1e-12,0))==np.sign(actual)).astype(float).where(valid)
                    records.append(dict(prefix=prefix,scope=scope,minutes=h,half=half,target=variable,
                        method=name,n=len(f),days=f.day.nunique(),direction_n=int(valid.sum()),
                        observed=daily(actual),predicted=daily(pred),mae=daily(abs(pred-actual)),direction=daily(hits)))
    return pd.DataFrame(records)


def run(out):
    out.mkdir(exist_ok=True,parents=True)
    flow, balance, pairs, windows_log, samples = zip(*(diagnose(p) for p in FOLDS))
    for name,df in (("support",pd.DataFrame(flow)),("balance",pd.concat(balance)),("pairs",pd.concat(pairs)),
                    ("windows",pd.concat(windows_log)),("responses",pd.concat(samples))):
        df.to_csv(out/(name+".csv"),index=False)
    rows = pd.concat(samples,ignore_index=True)
    result = summarize(rows) if len(rows) else pd.DataFrame()
    result.to_csv(out/"metrics.csv",index=False)
    print(pd.DataFrame(flow).to_string(index=False))
    if len(result):
        print(result.query("prefix==188 and half=='all' and target=='do'").to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    run(p.parse_args().out)
