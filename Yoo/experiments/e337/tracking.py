"""Select one feasible aeration request every 15 minutes in the second half of a pulse."""
import argparse
from copy import copy
import fcntl
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"e334"))
from recovery import AIR_MAX, HistoricalStudy, Selector, STEPS, WORLDS, continue_env, floors, forecast
from recovery import load_plans, observer, old, publish, recovery_brake, request, update_reference

PROJECT = "e337_pulse_tracking"
ARMS = ("joint","water","air")
SIGNALS = ("nh4","no3","do1","do2","do3","air")


def scalings(study,stage,dates):
    source = pd.read_pickle(study.prep/"data.pkl")
    days = np.array(source["days"]["train"][:84])
    units = []
    for i,d in enumerate(dates):
        train = np.delete(days,np.arange(i*7,i*7+7)) if stage=="fit" else days
        assert d not in train
        table = pd.concat([source["data"].loc[x,list(SIGNALS)] for x in train])
        units.append(table.std(ddof=0).to_numpy())
    scales = np.repeat(units,5,axis=0)
    assert (scales>0).all() and np.isfinite(scales).all()
    return scales


def choose(scores,arm):
    water,air,delivered = scores.transpose(2,0,1)
    value = water+air if arm=="joint" else water if arm=="water" else air
    tied = value == value.min(axis=1,keepdims=True)
    return np.where(tied,delivered,np.inf).argmin(axis=1)


@torch.no_grad()
def simulate(study,world,dates,plans,levels,units,dyn,arm, *, decision_rule=None):
    env = study.envs[world]
    obs = env.reset(old.all_episodes(dates,5))
    guard,ref_guard = (recovery_brake(study.forecast) for _ in range(2))
    control = Selector(plans)
    n = len(obs)
    codes = np.zeros(n,int)
    est = obs[:,:5].copy()
    ref_air,ref_zone = env.prev_air.copy(),env.prev_zone.copy()
    terminal = np.full((n,6),np.nan)
    scores = np.zeros((n,120,5,3))
    choice = np.full((n,120),-1,int)
    values = []
    for t in range(120):
        if t==95:
            env=continue_env(env,study.days)
        obs=env.obs()
        if t in STEPS:
            sensors=obs[:,[5,9]]
            np.testing.assert_array_equal(sensors,np.repeat(sensors[::5],5,axis=0))
            order=np.repeat(control(t//6,sensors[::5]),5)
            assert not codes[order>0].any()
            codes[order>0]=order[order>0]
        age=t-6*((codes-1)//3)
        active=(codes>0)&(age>=0)&(age<12)
        second=active&(age>=6)
        actor=study.agent.act_det(obs)[:,0]
        scheduled=request(actor,codes,t,"conditional",env.state,levels)
        command,_=guard(obs,scheduled,env)
        if active.any():
            start=active&(age==0)
            est[start]=obs[start,:5]
            ref_air[start]=env.prev_air[start]
            ref_zone[start]=env.prev_zone[start]
            ref_obs=obs.copy()
            ref_obs[active,:5]=est[active]
            ref_obs[active,-1]=ref_air[active]/AIR_MAX
            ref_env=copy(env)
            ref_env.state=ref_obs[:,:5].copy()
            ref_env.prev_air=np.where(active,ref_air,env.prev_air)
            ref_env.prev_zone=np.where(active[:,None],ref_zone,env.prev_zone)
            nominal=study.agent.act_det(ref_obs)[:,0]
            nominal_command,_=ref_guard(ref_obs,nominal,ref_env)
            nominal_air=old.action_to_air(nominal_command)[active]
            exo=env.x["exo"][active,t]
            frac=env.x["frac"][active,t]
            nominal_zone=frac*nominal_air[:,None]
            nominal_prediction=forecast(dyn,est[active],exo,nominal_zone,ref_zone[active])
            factual_prediction=forecast(dyn,obs[active,:5],exo,
                                          frac*old.action_to_air(command)[active,None],env.prev_zone[active])
            if second.any():
                track=second[active]
                candidates=[command.copy()]
                for alternative in (old.scale(actor,800),actor,old.scale(actor,1100),nominal):
                    option=np.where(second,alternative,scheduled)
                    action,_=guard(obs,option,env)
                    candidates.append(action)
                actions=np.stack(candidates,axis=1)[second]
                flows=old.action_to_air(actions)
                count=len(flows)
                compare_water=obs[second,:5]
                predictions=[factual_prediction[track]]
                for j in range(1,5):
                    predictions.append(forecast(dyn,compare_water,exo[track],frac[track]*flows[:,j,None],
                                                env.prev_zone[second]))
                predictions=np.stack(predictions,axis=1)
                error=(predictions-nominal_prediction[track,None,:])/units[second,None,:5]
                water_loss=(error**2).mean(axis=2)
                flow_loss=((flows-nominal_air[track,None])/units[second,5,None])**2
                options=np.stack((water_loss,flow_loss,flows),axis=2)
                which=(choose(options,arm) if decision_rule is None else
                       decision_rule(t,second,options,predictions))
                scores[second,t]=options
                choice[second,t]=which
                command[second]=actions[np.arange(count),which]
                factual_prediction[track]=predictions[np.arange(count),which]
            same=((est[active]==obs[active,:5]).all(axis=1)
                  &(ref_zone[active]==env.prev_zone[active]).all(axis=1)
                  &(nominal_air==old.action_to_air(command)[active]))
        _,_,_,_,info=env.step(command)
        np.testing.assert_array_equal(info["air"],old.action_to_air(command))
        values.append(np.column_stack((info["air"],env.state[:,0],env.state[:,2:].max(axis=1))))
        if active.any():
            measured=env.obs()[active,:5]
            new=update_reference(measured,nominal_prediction,factual_prediction,dyn.hi)
            new[same]=measured[same]
            est[active],ref_air[active],ref_zone[active]=new,nominal_air,nominal_zone
            last=active&(age==11)
            terminal[last,:5],terminal[last,5]=env.state[last],env.prev_air[last]
    return dict(day=np.repeat(dates,5),member=env.member.copy(),code=codes,options=scores,choice=choice,
                terminal=terminal,units=units,**dict(zip(("air","nh4","max_do"),np.stack(values,axis=1).transpose(2,0,1))))


def verify(data,base,arm):
    for k in ("day","member","code"):
        np.testing.assert_array_equal(data[k],base[k])
    code=data["code"]
    start=6*((code-1)//3)
    t=np.arange(120)[None,:]
    eligible=(code[:,None]>0)&(t>=start[:,None]+6)&(t<start[:,None]+12)
    np.testing.assert_array_equal(data["choice"]>=0,eligible)
    opts=data["options"][eligible]
    assert np.isfinite(opts).all()
    for row,index in zip(opts,data["choice"][eligible],strict=True):
        def priority(i):
            water,air,flow=row[i]
            loss=water+air if arm=="joint" else water if arm=="water" else air
            return (loss,flow,i)
        assert min(range(5),key=priority)==index
    np.testing.assert_array_equal(opts[np.arange(len(opts)),data["choice"][eligible],2],data["air"][eligible])
    changes=np.zeros_like(eligible)
    changes[eligible]=opts[:,0,2]!=data["air"][eligible]
    for k in ("air","nh4","max_do"):
        prefix=changes.cumsum(axis=1)==0
        np.testing.assert_array_equal(data[k][prefix],base[k][prefix])
    assert np.isfinite(data["terminal"][code>0]).all() and np.isnan(data["terminal"][code==0]).all()


def run(root,seed):
    study=HistoricalStudy(seed,root/PROJECT)
    dyn=observer(root)
    for stage in ("fit","check"):
        dates=study.dates[stage]
        plans=load_plans(root,seed,stage,dates)
        levels,_,_=floors(study,stage,dates)
        units=scalings(study,stage,dates)
        for world in WORLDS:
            cell=Path(f"s{seed}")/stage/world
            folder=root/PROJECT/cell
            folder.mkdir(parents=True,exist_ok=True)
            with np.load(root/"e332_bounded_cuts"/cell/"conditional.npz") as f:
                base=dict(f)
            for arm in ARMS:
                path=folder/(arm+".npz")
                if not path.exists():
                    data=simulate(study,world,dates,plans,levels,units,dyn,arm)
                    verify(data,base,arm)
                    publish(path,**data)
                with np.load(path) as f:
                    verify(dict(f),base,arm)
                print(seed,stage,world,arm,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,required=True,choices=range(10,15))
    a=p.parse_args()
    dest=a.root/PROJECT/f"s{a.seed}"
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(a.root,a.seed)
