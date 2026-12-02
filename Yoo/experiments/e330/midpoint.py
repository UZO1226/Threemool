"""Evaluate a single decision to retain or release the second half of an existing aeration pulse."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e325"))
from overnight import HistoricalStudy, WORLDS, calendar_windows, coast, physical_step, recovery_brake, save_complete
from grid_data import factor, park, publish
from profiles import water_and_air

PROJECT = "e330_midpoint_opportunity"
STAGES = ("fit", "check")
KEYS = ("air", "nh4", "max_do")
HORIZONS = (("day", 95), ("total", 120))


@torch.no_grad()
def replay(study, world, dates, codes, release):
    env = study.envs[world]
    env.reset(park.choices.old.all_episodes(dates, 5))
    guard = recovery_brake(study.forecast)
    start = 6*((codes-1)//3)
    active = codes>0
    middle = start+6
    n = len(codes)
    before = np.full((n,2), np.nan)
    features = np.full((n,3), np.nan)
    midpoint = np.full((n,env.obs().shape[1]+env.prev_zone.shape[1]), np.nan)
    air = np.zeros(n)
    history, scales = [], []
    for t in range(95):
        beginning = active & (t==start)
        decision = active & (t==middle)
        if beginning.any() or decision.any():
            obs = env.obs()
            sensors = np.column_stack((obs[:,0],obs[:,2:5].max(axis=1)))
            before[beginning] = sensors[beginning]
            features[decision,:2] = sensors[decision]-before[decision]
            features[decision,2] = air[decision]
            midpoint[decision] = np.column_stack((obs,env.prev_zone))[decision]
        scale = factor(codes,t)
        if release:
            scale = np.where(t>=middle,1000,scale)
        values = physical_step(study,env,guard,scale)
        first_half = active & (t>=start) & (t<middle)
        air[first_half] += .25*values[first_half,0]
        history.append(values)
        scales.append(scale)
    physical = np.concatenate((np.stack(history,axis=1),coast(study,env,guard)),axis=1)
    return physical,np.stack(scales,axis=1),features,midpoint


def run(root,seed,stage):
    study = HistoricalStudy(seed,root/PROJECT)
    calendar_windows(study,(stage,))
    dates = np.asarray(study.dates[stage])
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for world in WORLDS:
            source = root/"e325_overnight"/f"s{seed}"/stage/world
            dest = study.out/stage/(world+".npz")
            dest.parent.mkdir(parents=True,exist_ok=True)
            with np.load(source/"interleaved.npz") as policy, np.load(source/"neutral.npz") as neutral:
                codes = policy["code"]
                np.testing.assert_array_equal(policy["day"],np.repeat(dates,5))
                np.testing.assert_array_equal(policy["member"],np.tile(np.arange(5),len(dates)))
                np.testing.assert_array_equal(codes,np.repeat(codes[::5],5))
                keep = np.stack([policy[k] for k in KEYS],axis=2)
                base = np.stack([neutral[k] for k in KEYS],axis=2)
                if not dest.exists():
                    full,scales,observed,state = replay(study,world,dates,codes,False)
                    np.testing.assert_array_equal(full,keep)
                    np.testing.assert_array_equal(scales,policy["scale"][:,:95])
                    early,short_scales,features,state2 = replay(study,world,dates,codes,True)
                    np.testing.assert_array_equal(state,state2)
                    np.testing.assert_array_equal(observed,features)
                    cutoff = 6*((codes-1)//3)+6
                    for i,code in enumerate(codes):
                        end = cutoff[i] if code else 120
                        np.testing.assert_array_equal(full[i,:end],early[i,:end])
                        np.testing.assert_array_equal(short_scales[i,:end],scales[i,:end])
                        np.testing.assert_array_equal(short_scales[i,end:],1000)
                        if code:
                            np.testing.assert_allclose(features[i,2],.25*full[i,end-6:end,0].sum(),rtol=0,atol=1e-10)
                    publish(dest,day=policy["day"],member=policy["member"],code=codes,features=features,
                            midpoint=state,release=early)
                with np.load(dest) as f:
                    np.testing.assert_array_equal(f["code"],codes)
                    np.testing.assert_array_equal(f["day"],policy["day"])
                    np.testing.assert_array_equal(f["member"],policy["member"])
                    assert f["release"].shape==keep.shape==base.shape and np.isfinite(f["release"]).all()
                    assert np.isfinite(f["features"][codes>0]).all() and np.isnan(f["features"][codes==0]).all()
            print(seed,stage,world,"shared midpoint and physical prefix verified",flush=True)


def calendars(active):
    eligible = np.flatnonzero(active)
    count = 2**len(eligible)
    bits = (np.arange(count)[:,None] >> np.arange(len(eligible))) & 1
    result = np.zeros((count,len(active)),int)
    result[:,eligible] = bits
    return result


def evaluate(cost, neutral, switches, members):
    # Each day has identical exogenous data across arms. Choose one arm for the entire date.
    choices = cost[0].sum(axis=0) + np.einsum("cd,dsj->csj",switches,cost[1]-cost[0])
    delta = choices/(members*switches.shape[1])
    gain = -100*choices[:,:,0]/neutral.sum(axis=0)[None,:]
    safe = (delta[:,:,1:] <= [0,0,.05]).all(axis=2)
    return gain,safe,delta


def probe():
    a = calendars(np.array([True,False,True]))
    assert len(a)==4 and len(np.unique(a,axis=0))==4 and not a[:,1].any()
    cost = np.zeros((2,3,4,4))
    cost[0,:,:,0] = -1
    cost[1] = cost[0]
    cost[1,0,:,0] = -3
    cost[1,2,2,1] = 1
    base = np.full((3,4),100.)
    gain,safe,delta = evaluate(cost,base,a,5)
    assert np.array_equal(a[np.argmax(np.where(safe.all(1),gain.min(1),-np.inf))],[1,0,0])
    for i,switch in enumerate(a):
        exact = np.stack([cost[arm,d] for d,arm in enumerate(switch)]).sum(axis=0)
        np.testing.assert_allclose(delta[i],exact/15)
        np.testing.assert_allclose(gain[i],-100*exact[:,0]/base.sum(axis=0))
    assert not calendars(np.zeros(3,bool)).any()


def report(root):
    out = root/PROJECT
    bounds, cells, witnesses, failures = [], [], [], []
    reference = pd.read_csv(root/"e325_overnight"/"physical.csv").query("method=='interleaved'").set_index(["seed","stage","world","horizon"])
    for seed in range(10,15):
        for stage in STAGES:
            worlds, volumes = [], []
            for world in WORLDS:
                old = root/"e325_overnight"/f"s{seed}"/stage/world
                with np.load(out/f"s{seed}"/stage/(world+".npz")) as f, np.load(old/"interleaved.npz") as keep, np.load(old/"neutral.npz") as base:
                    if world==WORLDS[0]:
                        dates,codes = f["day"][::5],f["code"][::5]
                    np.testing.assert_array_equal(f["day"],np.repeat(dates,5))
                    np.testing.assert_array_equal(f["code"],np.repeat(codes,5))
                    np.testing.assert_array_equal(f["day"],base["day"])
                    np.testing.assert_array_equal(f["member"],base["member"])
                    keep_values,base_values = [np.stack([x[k] for k in KEYS],axis=2) for x in (keep,base)]
                    early_values = f["release"]
                for _,end in HORIZONS:
                    neutral = water_and_air(base_values[:,:end]).reshape(len(dates),5,4).sum(axis=1)
                    arms = [water_and_air(x[:,:end]).reshape(len(dates),5,4).sum(axis=1)-neutral
                            for x in (keep_values,early_values)]
                    worlds.append(np.stack(arms))
                    volumes.append(neutral[:,0])
            switches = calendars(codes>0)
            gain,safe,delta = evaluate(np.stack(worlds,axis=2),np.stack(volumes,axis=1),switches,5)
            feasible = safe.all(axis=1)
            worst = gain.min(axis=1)
            options = {"continue":0, "release":len(switches)-1}
            if feasible.any():
                options["oracle"] = int(np.argmax(np.where(feasible,worst,-np.inf)))
            bounds.append(dict(seed=seed,stage=stage,calendars=len(switches),active_days=int((codes>0).sum()),
                               safe=int(feasible.sum()),positive=int((feasible & (worst>0)).sum()),
                               half=int((feasible & (worst>=.5)).sum()),best_pct=worst[options["oracle"]] if feasible.any() else np.nan))
            if stage=="fit":
                for i,world in enumerate(WORLDS):
                    prior=reference.loc[(seed,stage,world,"total")]
                    if prior.saving_pct<=0 and prior.nh>0:
                        k=2*i+1
                        recovered=(gain[:,k]>0) & (delta[:,k,1]<=0)
                        failures.append(dict(seed=seed,world=world,prior_pct=prior.saving_pct,prior_nh=prior.nh,
                                             calendars=len(switches),recover_both=int(recovered.sum()),
                                             recover_with_local_water=int((recovered & safe[:,k]).sum()),
                                             recover_with_all_water=int((recovered & feasible).sum()),
                                             release=bool(recovered[options["release"]]),
                                             oracle=bool(recovered[options["oracle"]]) if "oracle" in options else None))
            for name,idx in options.items():
                for i,world in enumerate(WORLDS):
                    for j,(h,_) in enumerate(HORIZONS):
                        scenario=2*i+j
                        d=delta[idx,scenario]
                        value=gain[idx,scenario]
                        if name=="continue":
                            prior=reference.loc[(seed,stage,world,h)]
                            np.testing.assert_allclose([*d,value],prior[["air","nh","do","mean_nh4","saving_pct"]].to_numpy(float),rtol=0,atol=1e-9)
                        cells.append(dict(seed=seed,stage=stage,arm=name,world=world,horizon=h,air=d[0],nh=d[1],
                                          do=d[2],mean_nh4=d[3],saving_pct=value,positive=bool(safe[idx,scenario] and value>0)))
                if name=="oracle":
                    witnesses.extend(dict(seed=seed,stage=stage,day=d,code=int(code),release=bool(bit))
                                     for d,code,bit in zip(dates,codes,switches[idx],strict=True))
    assert len(failures)==6
    save_complete(pd.DataFrame(failures),out/"six_conditions.csv")
    bounds=pd.DataFrame(bounds)
    for name,frame in (("bounds",bounds),("cells",pd.DataFrame(cells)),("witness",pd.DataFrame(witnesses))):
        save_complete(frame,out/(name+".csv"))
    result=bounds.assign(positive=bounds.positive>0,half=bounds.half>0).groupby("seed")[["positive","half"]].all()
    save_complete(result.reset_index(),out/"by_seed.csv")
    print(result.to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=(*STAGES,"probe","report"))
    p.add_argument("--seed",type=int,choices=range(10,15))
    a=p.parse_args()
    probe()
    if a.phase=="report":
        report(a.root)
    elif a.phase!="probe":
        if a.seed is None:
            p.error("--seed is required for simulation")
        run(a.root,a.seed,a.phase)
