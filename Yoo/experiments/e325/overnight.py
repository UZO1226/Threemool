"""Follow a frozen daily aeration intervention to 06:12 without resetting the plant or controller."""
import argparse
from copy import copy
from datetime import date, timedelta
import fcntl
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP/"e324"))
from grid_data import HistoricalStudy, WORLDS, physical_step, publish, recovery_brake, rollout
from profiles import PROFILES, water_and_air
from run_common import options, read_tables
from summary import save_complete

PROJECT = "e325_overnight"
STAGES = ("fit","check")
HORIZONS = {"day":slice(0,95),"tail":slice(95,120),"total":slice(0,120)}
POLICIES = ("coarse","interleaved")
ANCHORS = {f"t{step}_{name}":3*(step//6)+profile
           for step in (72,78) for profile,name in enumerate(("flat","front","back"),1)}


def successor(day):
    return (date.fromisoformat(str(day)) + timedelta(days=1)).isoformat()


def calendar_windows(study,stages):
    index=pd.read_pickle(study.prep/"data.pkl")["data"].index
    rows=[]
    for stage in stages:
        for d in study.dates[stage]:
            start=pd.Timestamp(d)
            period=index[(index>=start)&(index<start+pd.Timedelta(days=2))]
            expected=pd.date_range(start+pd.Timedelta(minutes=12),periods=192,freq="15min")
            np.testing.assert_array_equal(period.to_numpy(),expected.to_numpy())
            assert period[96].date().isoformat()==successor(d)
            rows.append(dict(stage=stage,day=d,start=period[0],coarse_late=period[72],
                             shifted_late=period[78],day_end=period[95],next_start=period[96],
                             total_end=period[120]))
    return pd.DataFrame(rows)


def continue_env(env, records, *, following=None):
    assert env.t == env.T == 95
    extended=copy(env)
    extended.T=120
    extended.x=env.x.copy()
    next_dates=[successor(d) if following is None else following[d] for d,_ in env.episodes]
    next_records=[records[d] for d in next_dates]
    for key in ("exo","frac"):
        assert env.x[key].shape[1]==96
        after=np.stack([r[key][:25] for r in next_records])
        extended.x[key]=np.concatenate((env.x[key],after),axis=1)
        np.testing.assert_array_equal(extended.x[key][:,95],env.x[key][:,-1])
        np.testing.assert_array_equal(extended.x[key][:,96:],after)
    for key in ("state","prev_air","prev_zone"):
        setattr(extended,key,getattr(env,key).copy())
    return extended


def codes_and_reference(root, seed, stage, world, method, dates):
    cell=Path(f"s{seed}")/stage/world
    if method in ANCHORS:
        return np.full(len(dates),ANCHORS[method]),None
    if method=="neutral":
        return np.zeros(len(dates),int),root/"e281_flow_memory"/cell/"baseline.npz"
    path=(root/"e302_load_crossing"/cell/"load.npz" if method=="coarse" else
          root/"e324_interleaved_starts"/cell/"interleaved.npz")
    with np.load(path) as f:
        np.testing.assert_array_equal(f["day"],np.repeat(dates,5))
        codes=f["code"][::5]
        np.testing.assert_array_equal(f["code"],np.repeat(codes,5))
    if method=="coarse":
        codes=np.where(codes>0,6*((codes-1)//3)+(codes-1)%3+1,0)
    return codes,path


def verify(trace,codes,dates,reference):
    np.testing.assert_array_equal(trace["code"],np.repeat(codes,5))
    np.testing.assert_array_equal(trace["day"],np.repeat(dates,5))
    np.testing.assert_array_equal(trace["member"],np.tile(np.arange(5),len(dates)))
    np.testing.assert_array_equal(trace["next_day"],np.repeat([successor(d) for d in dates],5))
    for key in ("scale","air","nh4","max_do"):
        assert trace[key].shape==(len(dates)*5,120) and np.isfinite(trace[key]).all()
    expected=np.full((len(codes),120),1000)
    for i,c in enumerate(codes):
        if c:
            start=6*((c-1)//3)
            expected[i,start:start+12]=np.repeat(PROFILES[(c-1)%3+1],6)
    np.testing.assert_array_equal(trace["scale"],np.repeat(expected,5,axis=0))
    if reference is not None:
        with np.load(reference) as f:
            for k in ("day","member"):
                np.testing.assert_array_equal(trace[k],f[k])
            for k in ("air","nh4","max_do","scale"):
                if k in f:
                    np.testing.assert_array_equal(trace[k][:,:95],f[k])


@torch.no_grad()
def coast(study,env,guard, *, following=None):
    extended=continue_env(env,study.days,following=following)
    neutral=np.full(len(extended.member),1000)
    tail=np.stack([physical_step(study,extended,guard,neutral) for _ in range(25)],axis=1)
    assert extended.t==120 and env.t==95
    return tail


@torch.no_grad()
def simulate_control(study,world,dates,selector, *, following=None):
    guard=recovery_brake(study.forecast)
    ref=rollout(study,world,dates,selector,guard=guard)
    env=study.envs[world]
    np.testing.assert_array_equal(env.prev_air,ref["air"][:,-1])
    np.testing.assert_array_equal(env.state[:,0],ref["nh4"][:,-1])
    np.testing.assert_array_equal(env.state[:,2:].max(axis=1),ref["max_do"][:,-1])
    tail=coast(study,env,guard,following=following)
    for j,key in enumerate(("air","nh4","max_do")):
        ref[key]=np.concatenate((ref[key],tail[:,:,j]),axis=1)
    ref["scale"]=np.pad(ref["scale"],((0,0),(0,25)),constant_values=1000)
    ref["next_day"]=np.repeat([successor(d) if following is None else following[d] for d in dates],5)
    return ref


def simulate(study,world,dates,codes):
    def selector(slot,sensors):
        return np.where((codes>0)&((codes-1)//3==slot),codes,0)
    return simulate_control(study,world,dates,selector)


def metrics(trace,t):
    air,nh,do=[trace[k][:,t] for k in ("air","nh4","max_do")]
    return np.array([.25*air.sum(axis=1).mean(),15*(nh>4).sum(axis=1).mean(),
                     15*(do>2).sum(axis=1).mean(),nh.mean()])


def compare(trace,base):
    delta={}
    out=[]
    for h,t in HORIZONS.items():
        a,b=metrics(trace,t),metrics(base,t)
        change=a-b
        pct=100*(1-a[0]/b[0])
        safe=bool((change[1:]<=[0,0,.05]).all())
        out.append(dict(horizon=h,air=change[0],nh=change[1],do=change[2],mean_nh4=change[3],
                        saving_pct=pct,positive=(safe and pct>0),half=(safe and pct>=.5)))
        delta[h]=change
    joined=delta["day"]+delta["tail"]
    joined[3]=(95*delta["day"][3]+25*delta["tail"][3])/120
    np.testing.assert_allclose(joined,delta["total"],rtol=0,atol=1e-9)
    return out


def run(root,seed,phase,stages=STAGES):
    study=HistoricalStudy(seed,root/PROJECT)
    calendar_windows(study,stages)
    methods=("neutral","coarse",*ANCHORS) if phase=="fixed" else ("neutral","interleaved")
    with (study.out/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in stages:
            dates=np.asarray(study.dates[stage])
            rows=[]
            for world in WORLDS:
                folder=study.out/stage/world
                folder.mkdir(parents=True,exist_ok=True)
                for name in methods:
                    path=folder/(name+".npz")
                    codes,reference=codes_and_reference(root,seed,stage,world,name,dates)
                    if not path.is_file():
                        data=simulate(study,world,dates,codes)
                        verify(data,codes,dates,reference)
                        publish(path,**data)
                    with np.load(path) as saved:
                        trace=dict(saved)
                    verify(trace,codes,dates,reference)
                    if name=="neutral":
                        base=trace
                    else:
                        for row in compare(trace,base):
                            rows.append(dict(seed=seed,stage=stage,world=world,method=name,**row))
                print(seed,stage,world,phase,"verified",flush=True)
            save_complete(pd.DataFrame(rows),study.out/f"{phase}_{stage}.csv")


def check_anchor_costs(root,seed,stage):
    tables=read_tables(root,seed,stage,False)
    for table,world in zip(tables,WORLDS,strict=True):
        cell=root/PROJECT/f"s{seed}"/stage/world
        coarse=options(table["delta"])
        def prefix_cost(archive):
            values=np.stack([archive[k][:,:95] for k in ("air","nh4","max_do")],axis=2)
            return water_and_air(values)
        with np.load(cell/"neutral.npz") as base:
            days=base["day"]
            for key in ("day","member"):
                np.testing.assert_array_equal(table[key],base[key])
            neutral=prefix_cost(base)
        # A separate shifted-time library exists for every historical fit date.
        if stage=="fit":
            shifted=[]
            for d in days[::5]:
                path=root/"e324_interleaved_starts"/f"s{seed}"/"training"/world/f"{d}.npz"
                with np.load(path) as data:
                    assert data["day"].item()==d
                    np.testing.assert_array_equal(data["member"],np.arange(5))
                    shifted.append(data["outcomes"])
            shifted=np.concatenate(shifted)
        for name,code in ANCHORS.items():
            if code>39 and stage!="fit":
                continue
            with np.load(cell/(name+".npz")) as trace:
                measured=prefix_cost(trace)-neutral
            measured[:,0]*=-1
            profile=(code-1)%3+1
            stored=coarse if code<=39 else shifted
            np.testing.assert_allclose(measured,stored[:,18+profile],rtol=0,atol=1e-9)


def horizon_changes(df):
    keys=["seed","stage","world","method"]
    arms=df[df.horizon!="tail"].pivot(index=keys,columns="horizon",values="positive")
    assert not arms.isna().any().any()
    arms=arms.assign(lost=arms.day & ~arms.total, gained=~arms.day & arms.total)
    counts=arms.groupby("method").agg(cells=("day","size"),day_pass=("day","sum"),
                                     total_pass=("total","sum"),lost=("lost","sum"),gained=("gained","sum"))
    np.testing.assert_array_equal(counts.day_pass-counts.lost+counts.gained,counts.total_pass)
    return counts.reset_index()


def report(root):
    out=root/PROJECT
    for seed in range(10,15):
        for stage in STAGES:
            check_anchor_costs(root,seed,stage)
    df=pd.concat([pd.read_csv(out/f"s{s}"/f"{phase}_{stage}.csv")
                  for s in range(10,15) for phase in ("fixed","learned") for stage in STAGES],ignore_index=True)
    assert len(df)==480 and not df.duplicated(["seed","stage","world","method","horizon"]).any()
    for m,path,original in (("coarse","e302_load_crossing","load"),("interleaved","e324_interleaved_starts","interleaved")):
        old=pd.read_csv(root/path/"historical_metrics.csv")
        keys=["seed","stage","world"]
        target=old[old.method==original].set_index(keys).sort_index()
        check=df[(df.method==m)&(df.horizon=="day")].set_index(keys).sort_index()
        pd.testing.assert_index_equal(target.index,check.index)
        cols=["air","nh","do","mean_nh4","saving_pct"]
        np.testing.assert_allclose(target[cols],check[cols],atol=1e-9,rtol=0)
        np.testing.assert_array_equal(target.strong,check.positive)
    grouped=df[df.horizon!="tail"].groupby(["method","seed","horizon"])[["positive","half"]].all().unstack("horizon")
    flags=grouped.copy()
    for criterion in ("positive","half"):
        flags[criterion,"both"]=flags[criterion,"day"]&flags[criterion,"total"]
    flags.columns=["_".join(c) for c in flags.columns]
    save_complete(df,out/"physical.csv")
    save_complete(horizon_changes(df),out/"horizon_changes.csv")
    save_complete(flags.reset_index(),out/"joint_by_seed.csv")
    result=flags.groupby("method").sum()
    save_complete(result.reset_index(),out/"verdict.csv")
    print(result.to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("fixed","learned","report"))
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--stage",choices=STAGES)
    a=p.parse_args()
    if a.phase=="report":
        report(a.root)
    else:
        if a.seed is None:
            p.error("fixed and learned phases need a seed")
        run(a.root,a.seed,a.phase,(a.stage,) if a.stage else STAGES)
