"""Fit and operate common causal timing policies under one or both physical follow-up horizons."""
import argparse
import fcntl
from pathlib import Path
import numpy as np
import pandas as pd

from training import PROJECT, HistoricalStudy, WORLDS, allowed_days, publish, successor
from overnight import compare, metrics, save_complete, simulate_control
from profiles import water_and_air
from control import Selector, eligible_days, fit, inputs, join_history, replay, verify_delivery

METHODS=("joint","short","long")
STAGES=("fit","check","early","late")
COST_KEYS=("air","nh4","max_do")


def masks(dates,all_days,stage):
    keep=eligible_days(dates,all_days,stage)
    # A label spans two consecutive dates; both must be outside the held week.
    return keep[:,:-1] & keep[:,1:]


def history(root,seed,all_days):
    short_days,short_cost,short_volume=join_history(root,seed)
    np.testing.assert_array_equal(short_days,all_days)
    cost_by_world,volume_by_world=[],[]
    for w,world in enumerate(WORLDS):
        costs,volumes=[],[]
        for i,d in enumerate(all_days[:-1]):
            file=root/PROJECT/f"s{seed}"/"training"/world/f"{d}.npz"
            with np.load(file) as f:
                assert f["day"].item()==d and f["next_day"].item()==successor(d)
                np.testing.assert_array_equal(f["member"],np.arange(5))
                cost=f["cost"].mean(axis=1)
                volume=f["volume"].mean(axis=1)
            np.testing.assert_allclose(cost[0],short_cost[w,i],rtol=0,atol=1e-9)
            np.testing.assert_allclose(volume[0],short_volume[w,i],rtol=0,atol=1e-9)
            # Use exactly the archived day-only costs for all three arms.
            cost[0]=short_cost[w,i]
            volume[0]=short_volume[w,i]
            costs.append(cost)
            volumes.append(volume)
        cost_by_world.append(np.stack(costs,axis=1))
        volume_by_world.append(np.stack(volumes,axis=1))
    return np.stack(cost_by_world,axis=1),np.stack(volume_by_world,axis=1)


def select(x,cost,volume):
    assert cost.shape==(2,2,len(x),43,4) and volume.shape==(2,2,len(x))
    result={}
    for name,hs in (("joint",slice(None)),("short",slice(0,1)),("long",slice(1,2))):
        c=cost[hs].reshape(-1,len(x),43,4)
        v=volume[hs].reshape(-1,len(x))
        result[name]=fit(x,c,v)["interleaved"]
    return result


def member_costs(trace):
    values=np.stack([trace[k] for k in COST_KEYS],axis=2)
    return water_and_air(values)


def score(trace,neutral):
    val,base=metrics(trace,slice(None)),metrics(neutral,slice(None))
    change=val-base
    gain=100*(1-val[0]/base[0])
    safe=(change[1:]<=[0.,0.,.05]).all()
    return dict(air=change[0],nh=change[1],do=change[2],mean_nh4=change[3],
                saving_pct=gain,positive=bool(safe and gain>0),half=bool(safe and gain>=.5))


def publish_rollout(path,study,world,dates,selector,long_days,following):
    actual=simulate_control(study,world,dates,selector,following=following)
    long_rows=np.isin(actual["day"],long_days)
    record={k:actual[k] for k in ("day","member","code","readings")}
    record.update({k:actual[k][:,:95] for k in (*COST_KEYS,"scale")})
    record.update({f"tail_{k}":actual[k][long_rows,95:] for k in COST_KEYS})
    record.update(tail_day=actual["next_day"][long_rows],tail_member=actual["member"][long_rows])
    np.testing.assert_array_equal(actual["scale"][:,95:],1000)
    publish(path,**record)


def operate(root,seed,stage):
    dev=stage in ("early","late")
    if dev and joint_count(root)<4:
        raise ValueError("joint historical gate failed")
    study=HistoricalStudy(seed,root/PROJECT)
    _,all_days=allowed_days(root,seed)
    dates=np.asarray(study.dates[stage])
    windows=inputs(study,all_days[:-1])
    now=inputs(study,dates)
    costs,volumes=history(root,seed,all_days)
    keep,groups=np.unique(masks(dates,all_days,stage),axis=0,return_inverse=True)
    with (study.out/".operate.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        plans={m:[None]*len(dates) for m in METHODS}
        for i,mask in enumerate(keep):
            trained=select(windows[mask],costs[:,:,mask],volumes[:,:,mask])
            for m,plan in trained.items():
                for j in np.flatnonzero(groups==i):
                    plans[m][j]=plan
        dest=study.out/f"rules_{stage}.npz"
        encoded={m:np.array([p.encode() for p in plans[m]]) for m in METHODS}
        locked=dict(encoded,day=dates,training_days=all_days[:-1],allowed=keep[groups])
        if not dest.exists():
            publish(dest,**locked)
        with np.load(dest) as f:
            for k,v in locked.items():
                np.testing.assert_array_equal(f[k],v)
        long_days=dates[20:-1] if dev else dates
        short_days=dates[20:] if dev else dates
        # Keep the 40-date simulation batch. Only the 19 scored dates with real next-day data are saved past step 95.
        following={d:(d if dev and d==dates[-1] else successor(d)) for d in dates}
        rows=[]
        for w,world in enumerate(WORLDS):
            folder=study.out/stage/world
            folder.mkdir(parents=True,exist_ok=True)
            for m in ("neutral",*METHODS):
                ids=np.zeros(len(dates),int) if m=="neutral" else replay(plans[m],now)
                path=folder/(m+".npz")
                if not path.exists():
                    selector=(lambda slot,sensors: np.zeros(len(sensors),int)) if m=="neutral" else Selector(plans[m])
                    publish_rollout(path,study,world,dates,selector,long_days,following)
                with np.load(path) as f:
                    data=dict(f)
                np.testing.assert_array_equal(data["day"],np.repeat(dates,5))
                np.testing.assert_array_equal(data["member"],np.tile(np.arange(5),len(dates)))
                np.testing.assert_array_equal(data["code"],np.repeat(ids,5))
                np.testing.assert_array_equal(data["readings"],now)
                np.testing.assert_array_equal(data["tail_day"],np.repeat([successor(d) for d in long_days],5))
                np.testing.assert_array_equal(data["tail_member"],np.tile(np.arange(5),len(long_days)))
                long_rows=np.isin(data["day"],long_days)
                short_rows=np.isin(data["day"],short_days)
                short={k:data[k][short_rows] for k in COST_KEYS}
                total={k:np.concatenate((data[k][long_rows],data["tail_"+k]),axis=1) for k in COST_KEYS}
                if m=="neutral":
                    base,base_short,base_total=data,short,total
                    with np.load(root/"e281_flow_memory"/f"s{seed}"/stage/world/"baseline.npz") as old:
                        for k in ("day","member",*COST_KEYS):
                            np.testing.assert_array_equal(data[k],old[k])
                    if not dev:
                        with np.load(root/"e325_overnight"/f"s{seed}"/stage/world/"neutral.npz") as old:
                            for k in COST_KEYS:
                                np.testing.assert_array_equal(total[k],old[k])
                    continue
                measured=verify_delivery(data,base,ids)
                if stage=="fit":
                    day_idx=pd.Index(all_days[:-1]).get_indexer(dates)
                    assert (day_idx>=0).all()
                    np.testing.assert_allclose(measured,costs[0,w,day_idx,ids],atol=1e-9,rtol=0)
                    measured_total=member_costs(total)-member_costs(base_total)
                    measured_total[:,0]*=-1
                    target=costs[1,w,day_idx,ids]
                    np.testing.assert_allclose(measured_total.reshape(-1,5,4).mean(axis=1),target,atol=1e-9,rtol=0)
                common=compare(total,base_total)
                all_day=score(short,base_short)
                for row in [dict(horizon="registered_day",**all_day),*common]:
                    rows.append(dict(seed=seed,stage=stage,world=world,method=m,
                                     dates=len(short_days) if row["horizon"]=="registered_day" else len(long_days),**row))
        save_complete(pd.DataFrame(rows),study.out/f"metrics_{stage}.csv")


def flags(root,stages):
    out=root/PROJECT
    frame=pd.concat([pd.read_csv(out/f"s{s}"/f"metrics_{stage}.csv")
                     for s in range(10,15) for stage in stages],ignore_index=True)
    keys=["method","seed","stage","world","horizon"]
    assert len(frame)==3*5*len(stages)*2*4 and not frame.duplicated(keys).any()
    whole=frame[frame.horizon!="tail"].copy()
    whole["passed"]=np.where(whole.stage.isin(["early","late"]),whole.half,whole.positive)
    paired=whole.groupby(["method","seed","stage"]).passed.all().unstack("stage")[list(stages)]
    paired["all_periods"]=paired.all(axis=1)
    return frame,paired


def daily_choices(root,stages):
    rows=[]
    for seed in range(10,15):
        for stage in stages:
            source=root/PROJECT/f"s{seed}"
            with np.load(source/f"rules_{stage}.npz") as rules:
                dates=rules["day"]
                training_days=rules["training_days"]
                included=rules["allowed"].sum(axis=1)
                assert len(training_days)==83 and len(included)==len(dates)
            ids={}
            for method in METHODS:
                for world in WORLDS:
                    with np.load(source/stage/world/(method+".npz")) as trace:
                        code=trace["code"][::5]
                        np.testing.assert_array_equal(trace["code"],np.repeat(code,5))
                        np.testing.assert_array_equal(trace["day"],np.repeat(dates,5))
                    if world==WORLDS[0]:
                        ids[method]=code
                    else:
                        np.testing.assert_array_equal(ids[method],code)
            historical=stage in STAGES[:2]
            if historical:
                other=root/"e324_interleaved_starts"/f"s{seed}"/stage/"raw"/"interleaved.npz"
                with np.load(other) as baseline:
                    np.testing.assert_array_equal(baseline["day"],np.repeat(dates,5))
                    original=baseline["code"][::5]
            for i in range(0 if historical else 20,len(dates)):
                actual={m:int(ids[m][i]) for m in METHODS}
                move=actual["joint"]
                rows.append(dict(seed=seed,stage=stage,day=dates[i],train_dates=int(included[i]),
                                 **actual,joint_active=move>0,versus_short=move!=actual["short"],
                                 versus_long=move!=actual["long"],
                                 e324=int(original[i]) if historical else None))
    return pd.DataFrame(rows)


def joint_count(root):
    return int(flags(root,STAGES[:2])[1].loc["joint","all_periods"].sum())


def probe():
    days=np.arange("2021-05-06","2021-07-29",dtype="datetime64[D]").astype(str)
    assert len(days)==84
    allowed=masks(days[::7],days,"fit")
    for row,d in zip(allowed,days[::7],strict=True):
        start=np.datetime64(d)
        excluded=set(np.arange(start,start+7).astype(str))
        for t in days[:-1][row]:
            assert t not in excluded and successor(t) not in excluded
    np.testing.assert_array_equal(allowed.sum(axis=1),[76,*[75]*10,76])
    x=np.zeros((21,14,2))
    v=np.full((2,2,len(x)),100.)
    cost=np.zeros((2,2,len(x),43,4))
    cost[:,:,:,1,0]=1
    cost[0,:,:,2,0]=2
    cost[1,:,:,2,1]=1
    cost[1,:,:,3,0]=3
    cost[0,:,:,3,2]=1
    plans=select(x,cost,v)
    # All sensor trajectories are equal, so direct evaluation of every constant action is exhaustive.
    for m,hs in (("short",[0]),("long",[1]),("joint",[0,1])):
        objective=[]
        for code in range(43):
            vals=cost[hs,:,:,code,:].mean(axis=2)
            objective.append(vals[:,:,0].min() if (vals[:,:,1:]<=[0,0,.05]).all() else -np.inf)
        expected=np.argmax(objective)
        assert expected=={"short":2,"long":3,"joint":1}[m]
        np.testing.assert_array_equal(replay([plans[m]]*len(x),x),expected)
    cost[:,:,:,1,0]=5
    assert all(p.at(0,0)==1 for p in select(x,cost,v).values())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("action",choices=["operate","historical","all"])
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--stage",choices=STAGES)
    a=p.parse_args()
    probe()
    if a.action=="operate":
        if a.seed is None or a.stage is None:
            p.error("operate requires seed and stage")
        operate(a.root,a.seed,a.stage)
    else:
        stages=STAGES[:2] if a.action=="historical" else STAGES
        frame,paired=flags(a.root,stages)
        verdict=paired.groupby("method").sum().reset_index()
        choices=daily_choices(a.root,stages)
        for name,t in (("metrics",frame),("by_seed",paired.reset_index()),("verdict",verdict),("choices",choices)):
            save_complete(t,a.root/PROJECT/f"{a.action}_{name}.csv")
        print(verdict.to_string(index=False))
