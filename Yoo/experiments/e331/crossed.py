"""Cross frozen feedback and FCSRL commands with the upstream supply floor and the Park shield."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"e329"))
from transfer import HistoricalStudy, WORLDS, LEVELS, choose, park, publish, recovery_brake, save_complete, water_and_air
from overnight import continue_env, successor

PROJECT = "e331_crossed_transfer"
STAGES = ("fit","check")
METRICS = ("air","nh","do","mean_nh4","saving_pct")
BINS = [2.,3.,3.5,4.,5.]
SHA = "c7dfec14ee140e12989eaf43e1bab273a60981a81c606307788e3ba1558d8f21"


def supply_floor(study):
    data = pd.read_pickle(study.prep/"data.pkl")
    days = data["days"]["train"]
    assert len(days)==108
    rows = pd.concat([data["data"].loc[d,["nh4","air"]] for d in days])
    bands = np.searchsorted(BINS,rows.nh4)
    return np.array([np.quantile(rows.air.to_numpy()[bands==b],.05) for b in range(6)])


def bounded(proposal, state, scale, floor):
    lower = floor[np.searchsorted(BINS,state[:,0].astype(np.float32))]
    plain = np.clip(np.maximum(proposal,lower),0,9000)
    adjusted = np.clip(np.maximum(proposal*scale,lower),0,9000)
    return np.maximum(adjusted,.9*plain)


@torch.no_grad()
def simulate(study, dates, world, base, executor, method, teacher, floor):
    env = study.envs[world]
    env.reset(park.choices.old.all_episodes(dates,5))
    guard = recovery_brake(study.forecast) if executor=="park" else None
    values,windows = [],[]
    for t in range(120):
        if t==95:
            env=continue_env(env,study.days)
        obs=env.obs()
        if t<84 and t%12==0:
            action=choose(method,env.state[:,0],t//12)
            windows.append(action)
        scale=LEVELS[action,int(t%12>=6)]/1000 if t<84 else 1.
        if base=="feedback":
            proposal=teacher.predict(np.column_stack((env.state,env.x["exo"][:,t,:4])))
        else:
            proposal=park.choices.old.action_to_air(study.agent.act_det(obs)[:,0])
        if executor=="floor":
            flow=bounded(proposal,env.state,scale,floor)
            command=park.choices.old.air_to_action(flow)
        else:
            assert base=="feedback"
            request=park.choices.old.air_to_action(np.clip(proposal*scale,0.,9000.))
            command,_=guard(obs,request,env)
        _,_,_,_,info=env.step(command)
        values.append(np.column_stack((info["air"],env.state[:,0],env.state[:,2:].max(axis=1))))
    assert env.t==120
    return dict(day=np.repeat(dates,5),member=np.tile(np.arange(5),len(dates)),next_day=np.repeat([successor(d) for d in dates],5),
                values=np.stack(values,axis=1),chosen=np.stack(windows,axis=1))


def verify_teacher(root,data,method):
    code="111" if method=="neutral" else "002"
    shard=int(code,4)//4
    with np.load(root/"e250"/f"train_{shard}.npz") as src:
        i=list(src["codes"]).index(code)
        lookup={(d,int(m)):j for j,(d,m) in enumerate(zip(src["day"],src["member"],strict=True))}
        use=data["member"]<4
        indices=[lookup[(d,int(m))] for d,m in zip(data["day"][use],data["member"][use],strict=True)]
        expected=src["metrics"][i,indices]
        ours=water_and_air(data["values"][use,:95])[:,[0,3,1,2]]
        np.testing.assert_allclose(ours,expected,rtol=0,atol=1e-7)
        np.testing.assert_array_equal(data["chosen"][use],src["actions"][i,indices])


def run(root,base,seed):
    output=root/PROJECT
    study=HistoricalStudy(seed,output)
    path=root/"e225/feedback.joblib"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    teacher=joblib.load(path) if base=="feedback" else None
    floor=supply_floor(study)
    group="feedback" if base=="feedback" else f"s{seed}"
    for stage in STAGES:
        dates=np.asarray(study.dates[stage])
        for world in WORLDS:
            for executor in (("floor","park") if base=="feedback" else ("floor",)):
                dest=output/group/stage/world/executor
                dest.mkdir(parents=True,exist_ok=True)
                for method in ("neutral","rule002"):
                    target=dest/(method+".npz")
                    if not target.exists():
                        trace=simulate(study,dates,world,base,executor,method,teacher,floor)
                        if (base,executor,world)==("feedback","floor","raw"):
                            verify_teacher(root,trace,method)
                        publish(target,**trace)
                    with np.load(target) as f:
                        np.testing.assert_array_equal(f["day"],np.repeat(dates,5))
                        np.testing.assert_array_equal(f["member"],np.tile(np.arange(5),len(dates)))
                        np.testing.assert_array_equal(f["next_day"],np.repeat([successor(d) for d in dates],5))
                        assert f["values"].shape==(len(dates)*5,120,3) and np.isfinite(f["values"]).all()
                        if (base,executor,world)==("feedback","floor","raw"):
                            verify_teacher(root,f,method)
                print(group,stage,world,executor,"verified",flush=True)


def report(root):
    out=root/PROJECT
    rows=[]
    for group in ("feedback",*[f"s{s}" for s in range(10,15)]):
        for stage in STAGES:
            for world in WORLDS:
                for executor in ("floor","park"):
                    source=(root/"e329_repeat_transfer"/group/stage/world if group!="feedback" and executor=="park"
                            else out/group/stage/world/executor)
                    costs={}
                    for method in ("neutral","rule002"):
                        with np.load(source/(method+".npz")) as f:
                            if "values" in f:
                                trace=f["values"]
                            else:
                                np.testing.assert_array_equal(f["day"],f["long_day"])
                                trace=np.concatenate((f["short"],f["tail"]),axis=1)
                            costs[method]=[water_and_air(trace[:,:end]).mean(axis=0) for end in (95,120)]
                    for h,neutral,changed in zip(("day","total"),costs["neutral"],costs["rule002"],strict=True):
                        delta=changed-neutral
                        pct=-100*delta[0]/neutral[0]
                        rows.append(dict(group=group,stage=stage,world=world,executor=executor,horizon=h,
                                         **dict(zip(METRICS,[*delta,pct])),passed=bool(pct>0 and (delta[1:]<=[0,0,.05]).all())))
    physical=pd.DataFrame(rows)
    assert len(physical)==96
    save_complete(physical,out/"metrics.csv")
    index=["stage","world","horizon"]
    old=pd.read_csv(root/"e329_repeat_transfer"/"historical_metrics.csv").query("method=='rule002'").set_index(["seed",*index]).sort_index()
    matched=physical[(physical.group!="feedback") & (physical.executor=="park")].copy()
    matched["seed"]=matched.group.str[1:].astype(int)
    matched=matched.set_index(["seed",*index]).sort_index()
    pd.testing.assert_index_equal(matched.index,old.index)
    np.testing.assert_allclose(matched[list(METRICS)],old[list(METRICS)],rtol=0,atol=1e-9)
    np.testing.assert_array_equal(matched.passed,old.passed)
    def arm(group,executor):
        return physical[(physical.group==group)&(physical.executor==executor)].set_index(index).sort_index()[list(METRICS)]
    teacher_floor=arm("feedback","floor")
    teacher_park=arm("feedback","park")
    contrasts=[]
    for seed in range(10,15):
        ff=arm(f"s{seed}","floor")
        fp=arm(f"s{seed}","park")
        effects={"actor_given_floor":ff-teacher_floor,"actor_given_park":fp-teacher_park,
                 "park_given_fcsrl":fp-ff,"park_given_feedback":teacher_park-teacher_floor}
        effects["interaction"]=effects["actor_given_park"]-effects["actor_given_floor"]
        np.testing.assert_allclose(effects["interaction"],effects["park_given_fcsrl"]-effects["park_given_feedback"],atol=1e-9,rtol=0)
        for name,df in effects.items():
            if name=="park_given_feedback" and seed!=10:
                continue
            contrasts.append(df.reset_index().assign(seed=None if name=="park_given_feedback" else seed,contrast=name))
    save_complete(pd.concat(contrasts,ignore_index=True),out/"contrasts.csv")
    print(physical.groupby(["group","executor","horizon"]).passed.sum().unstack().to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("feedback","fcsrl","report"))
    p.add_argument("--seed",type=int,choices=range(10,15))
    a=p.parse_args()
    if a.phase=="report":
        report(a.root)
    else:
        if a.phase=="fcsrl" and a.seed is None:
            p.error("FCSRL phase needs --seed")
        seed=10 if a.phase=="feedback" else a.seed
        group="feedback" if a.phase=="feedback" else f"s{seed}"
        group_dir=a.root/PROJECT/group
        group_dir.mkdir(parents=True,exist_ok=True)
        with (group_dir/".lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            run(a.root,a.phase,seed)
