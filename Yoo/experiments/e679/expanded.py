"""Evaluate fixed experts using additional completed sensor-response histories."""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e674"))
import nearby
from check_observable import observations, train_policy, select, physical
from recursive import cluster

KEY = nearby.policy.KEY + nearby.policy.ID
MODES = ("original","fixed_scale","expanded")


@dataclass
class Donors:
    frame: pd.DataFrame
    features: np.ndarray
    delta: np.ndarray
    baseline_days: pd.DataFrame


def components(code,paths,off):
    # low/release, low/correct, high/release, high/correct
    fork = 15+6*((code-1)//3)
    rows = np.arange(len(code))
    observed = []
    for trace in paths[::2]:
        pairs = [cluster.sensors(trace[rows,fork+j-2],trace[rows,fork+j-1]) for j in range(3)]
        observed.append(np.column_stack(pairs))
    x = np.tile(np.stack(observed,axis=1),(1,3,1))
    base = np.stack([physical(off,end) for end in nearby.ENDS],axis=1)
    outcomes = np.stack([physical(paths,end) for end in nearby.ENDS],axis=2)
    delta = np.tile(outcomes.transpose(1,0,2,3)-base[:,None],(1,3,1,1))
    return x,delta


def read_donors(root):
    calendar = pd.read_csv(HERE.parent/"e677/calendar.csv")
    receipt = pd.read_csv(HERE.parent/"e678/days.csv").set_index(["seed","world","day"])
    frames,features,costs,baselines = [],[],[],[]
    for seed,g in calendar.groupby("seed"):
        for world in ("raw","refit"):
            seen = set()
            for file in sorted((root/"e678_unique_prefix_donors"/f"s{seed}"/world).glob("batch_*.npz")):
                with np.load(file) as f:
                    ds,ms,code,off,use,path = (f[k] for k in ("day","member","code","neutral","eligible","traces"))
                for day in np.unique(ds):
                    assert day not in seen
                    seen.add(day)
                    mask = ds==day
                    np.testing.assert_array_equal(ms[mask],np.arange(5))
                    assert use[mask].sum()==receipt.loc[(seed,world,day),"eligible"]
                    base = [physical(off[mask],end)[:,0].mean() for end in nearby.ENDS]
                    baselines.append(dict(seed=seed,world=world,day=day,short=base[0],long=base[1]))
                if use.any():
                    x,delta = components(code[use],path,off[use])
                    frames.append(pd.DataFrame(dict(seed=seed,world=world,day=ds[use],member=ms[use])))
                    features.append(x)
                    costs.append(delta)
            assert seen==set(g.day)
    return Donors(pd.concat(frames,ignore_index=True),np.concatenate(features),np.concatenate(costs),pd.DataFrame(baselines))


def expert_choices(b,x,past,act,archive,cut):
    days = b.frame.day.iloc[act]
    wt = 1/days.map(days.value_counts()).to_numpy()
    norm = np.zeros_like(b.delta)
    groups = [past[g] for _,g in sorted(b.frame.iloc[past].groupby(["seed","world"]).indices.items())]
    for r in groups:
        norm[r] = b.delta[r]/nearby.policy.SCALE
        norm[r,:,:,0] *= 100/b.base[r,:,0].mean(axis=0)
    row = np.arange(len(x))
    ids = archive[cut+"_rows"]
    result = []
    for mode in ("group","pool"):
        for step,price in enumerate(archive[cut+"_"+mode+"_prices"]):
            cost = np.zeros((len(x),12))
            for w,r in zip(price,groups):
                cost[r] = (norm[r]*w).sum(axis=(-2,-1))/len(r)
            cost[act] /= wt[:,None]
            tail = train_policy(x,cost,act,wt,"joint")
            parent = select(x[:,0,:5],cost[row[:,None],tail],act,wt)
            arm = tail[row,parent]
            np.testing.assert_array_equal(arm[ids],archive[cut+"_"+mode+"_arms"][step])
            result.append(arm)
    return np.stack(result,axis=1)


def check_components(root,b,features):
    from all_prefixes import sources,reached,PROJECT
    inputs = reached.logs()
    for world in ("raw","refit"):
        key = 11,"fit",world
        day,member,code,_,off,release,_ = sources(root,key,inputs)
        suffix = Path("s11")/f"fit_{world}.npz"
        with np.load(root/"e416_four_flow_choices"/suffix) as f:
            widths = f["actions"][:2,:,[0,1]]
        use = (widths[:,:,0]==widths[:,:,1]).all(axis=0) & (code>0)
        with np.load(root/PROJECT/suffix) as f:
            paths = np.stack((release,f["traces"]),axis=1).reshape(12,*off.shape)
        rows = b.frame.groupby(nearby.policy.KEY).indices[key]
        x,d = components(code[use],paths[:4,use],off[use])
        np.testing.assert_array_equal(x,features[rows[use]])
        np.testing.assert_allclose(d,b.delta[rows[use]],rtol=0,atol=1e-9)
        print(world,use.sum(),"matched original sensor and cost rows",flush=True)


def week(b,donors,raw,cut,past,active,idx,menus,frame,mode):
    n = len(b.frame)
    trained = menus is not None
    info = []
    if trained:
        aux = np.flatnonzero((pd.to_datetime(donors.frame.day)+pd.Timedelta(days=1)<pd.Timestamp(cut)).to_numpy())
        if mode=="original":
            aux = aux[:0]
        pool = np.r_[active,n+aux]
        scales = pool if mode=="expanded" else active
        x = nearby.features(raw[:,0,:5],np.empty((len(raw),0)),scales)
        cost = np.zeros((len(frame),24,2,4))
        for world in ("raw","refit"):
            main = past[b.frame.world.to_numpy()[past]==world]
            baseline = b.base[main,:,0]
            if mode=="expanded":
                df = donors.baseline_days
                previous = (pd.to_datetime(df.day)+pd.Timedelta(days=1)<pd.Timestamp(cut)) & df.world.eq(world)
                # One row in df represents the average of five neutral members.
                baseline = np.vstack((baseline,np.repeat(df.loc[previous,["short","long"]].to_numpy(),5,axis=0)))
            denom = baseline.mean(axis=0)
            rows = active[b.frame.world.to_numpy()[active]==world]
            cost[rows] = b.delta[rows[:,None],menus[rows]]
            extra = aux[donors.frame.world.to_numpy()[aux]==world]
            cost[n+extra] = donors.delta[extra[:,None],menus[n+extra]]
            cost[np.r_[rows,n+extra],:,:,0] *= 100/denom
        cache = {}
    for i in idx:
        expert,dates,worst,air = 0,["",""],np.nan,np.nan
        if trained and b.frame.active.iat[i]:
            state = tuple(x[i])
            if state not in cache:
                cache[state] = nearby.predict(x,i,frame,cost,pool,"sensor")
            expert,dates,worst,air = cache[state]
        info.append(dict(row=i,cutoff=cut,mode=mode,expert=expert,raw_dates=dates[0],refit_dates=dates[1],
                         worst=worst,air=air))
    return info


def run(root,pilot,native_only):
    b,cuts,evaluation = nearby.load(root)
    x = observations(root,b)
    check_components(root,b,x)
    if native_only:
        test_bank = Donors(b.frame.iloc[:0].copy(),x[:0],b.delta[:0],pd.DataFrame(columns=["day","world","short","long"]))
    else:
        test_bank = read_donors(root)
        assert set(b.frame.day).isdisjoint(test_bank.baseline_days.day)
    frame = pd.concat((b.frame,test_bank.frame),ignore_index=True)
    raw = np.concatenate((x,test_bank.features))
    logs = []
    with np.load(HERE.parent/"e672/iterations.npz") as archive:
        for cut,idx in b.frame.groupby(cuts).indices.items():
            if pilot:
                if cut!="2021-07-26":
                    continue
                idx = idx[b.frame.seed.to_numpy()[idx]==11]
            earlier = pd.to_datetime(b.frame.day)+pd.Timedelta(days=1)<pd.Timestamp(cut)
            past = np.flatnonzero(earlier & b.frame.stage.eq("fit"))
            active = past[b.frame.active.to_numpy()[past]]
            menus = None
            if cut+"_rows" in archive:
                menus = expert_choices(b,raw,past,active,archive,cut)
                np.testing.assert_array_equal(menus[idx],evaluation[idx])
            for mode in (("original",) if native_only else MODES):
                logs.extend(week(b,test_bank,raw,cut,past,active,idx,menus,frame,mode))
            print(cut,len(idx),"weekly choices verified",flush=True)
    log = pd.DataFrame(logs).join(b.frame[KEY+["active"]],on="row")
    log["arm"] = evaluation[log.row,log.expert]
    original = log.query("mode=='original'").set_index(KEY)
    ref = pd.read_csv(HERE.parent/"e674/decisions.csv").query("mode=='sensor'").set_index(KEY).loc[original.index]
    for col in ("expert","arm","raw_dates","refit_dates"):
        np.testing.assert_array_equal(original[col].fillna(""),ref[col].fillna(""))
    metric = nearby.score(b,log,evaluation)
    keys = nearby.policy.KEY+["end","control"]
    a = metric.query("mode=='original'").set_index(keys)
    ref = pd.read_csv(HERE.parent/"e674/metrics.csv").query("mode=='sensor'").set_index(keys).loc[a.index]
    for col in ["saving","half",*nearby.FIELDS]:
        np.testing.assert_allclose(a[col],ref[col],atol=1e-9,rtol=0)
    seeds = metric.groupby(["mode","control","seed","stage"]).half.all().unstack("stage")
    if not pilot:
        seeds["both"] = seeds.fit & seeds.check
    print(seeds.groupby(["mode","control"]).sum().to_string(),flush=True)
    if not pilot and not native_only:
        for name,data in (("decisions",log.drop(columns="row")),("metrics",metric),("by_seed",seeds.reset_index())):
            data.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--native-only",action="store_true")
    a = p.parse_args()
    run(a.root,a.pilot,a.native_only)
