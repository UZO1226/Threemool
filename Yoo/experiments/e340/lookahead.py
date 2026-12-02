"""Predict the FCSRL and Park response during the next six transitions at pulse exit."""
import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"e338"))
from least_air import HistoricalStudy, WORLDS, choose, floors, load_plans, observer, publish, scalings, simulate
from tracking import AIR_MAX, forecast, old, recovery_brake

PROJECT="e340_exit_lookahead"
ARMS=("one_one","six_one","one_six","six_six")


def pick(costs,loss,ref,arm):
    constraint,objective=arm.split("_")
    i=np.arange(len(ref))
    immediate,whole=costs[:,:,0],costs[:,:,-1]
    first=immediate[:,:,1:] - immediate[i,ref,None,1:]
    ok=(first[:,:,:2]<=0).all(axis=2) & (immediate[:,:,3]<=immediate[i,ref,None,3]+.05)
    if constraint=="six":
        six=whole[:,:,1:]-whole[i,ref,None,1:]
        ok &= (six[:,:,:2]<=0).all(axis=2) & (whole[:,:,3]<=whole[i,ref,None,3]+.05)
    supply=(immediate if objective=="one" else whole)[:,:,0]
    assert ok[i,ref].all()
    return np.lexsort((loss,np.where(ok,supply,np.inf)),axis=1)[:,0]


def water_cost(flow,water):
    return np.stack((flow*.25,(water[...,0]>4).astype(float),
                     (water[...,2:].max(axis=-1)>2).astype(float),water[...,0]),axis=-1)


def project(study,dyn,guard,env,idx,flows,water):
    n=len(idx)
    state=water.reshape(-1,5)
    prev=flows.ravel()
    running=water_cost(prev,state)
    totals=[running.copy()]
    frac=np.repeat(env.x["frac"][idx,env.t],5,axis=0)
    exo=np.repeat(env.x["exo"][idx,env.t],5,axis=0)
    obs=np.repeat(env.obs()[idx],5,axis=0)
    context=SimpleNamespace(t=0,x={"exo":exo[:,None],"frac":frac[:,None]},member=np.repeat(env.member[idx],5))
    for ahead in range(1,6):
        context.state=state
        context.prev_air=prev
        context.prev_zone=frac*prev[:,None]
        obs[:,:5],obs[:,-1]=state,prev/AIR_MAX
        actor=study.agent.act_det(obs)[:,0]
        action,_=guard(obs,actor,context)
        flow=old.action_to_air(action)
        state=forecast(dyn,state.astype(np.float32),exo,frac*flow[:,None],context.prev_zone)
        running=running+water_cost(flow,state)
        snapshot=running.copy()
        snapshot[:,3]/=ahead+1
        totals.append(snapshot)
        prev=flow
    return np.stack(totals,axis=1).reshape(n,5,6,4)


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
            with np.load(root/"e337_pulse_tracking"/cell/"water.npz") as f:
                water=dict(f)
            folder=root/PROJECT/cell
            folder.mkdir(parents=True,exist_ok=True)
            p=folder/"plan.npz"
            validate_live=seed==10 and stage=="fit"
            if not p.exists() or (validate_live and not (folder/"live.npz").exists()):
                env=study.envs[world]
                n=len(water["code"])
                counts=np.zeros(n,int)
                out=np.zeros((n,5,6,4))
                options=np.zeros((n,5,3))
                reference=np.zeros(n,int)
                cuts=np.full(n,-1)
                guard=recovery_brake(study.forecast)
                def rule(t,active,scores,pred):
                    ids=np.flatnonzero(active)
                    counts[ids]+=1
                    last=counts[ids]==6
                    chosen=choose(scores,"water")
                    if last.any():
                        idx=ids[last]
                        costs=project(study,dyn,guard,env,idx,scores[last,:,2],pred[last])
                        out[idx],options[idx],reference[idx],cuts[idx]=costs,scores[last],chosen[last],t
                        if validate_live:
                            chosen[last]=pick(costs,scores[last,:,0],chosen[last],"six_six")
                    return chosen
                data=simulate(study,world,dates,plans,levels,units,dyn,"water",decision_rule=rule)
                np.testing.assert_array_equal(data["code"],water["code"])
                np.testing.assert_array_equal(counts,6*(water["code"]>0))
                active=counts>0
                ids=np.flatnonzero(active)
                np.testing.assert_array_equal(cuts[ids],6*((water["code"][ids]-1)//3)+11)
                np.testing.assert_array_equal(reference[ids],water["choice"][ids,cuts[ids]])
                np.testing.assert_array_equal(options[ids],water["options"][ids,cuts[ids]])
                np.testing.assert_array_equal(out[ids,:,0,0],options[ids,:,2]*.25)
                if validate_live:
                    publish(folder/"live.npz",**{k:data[k] for k in ("air","nh4","max_do","choice")})
                else:
                    for k in ("air","nh4","max_do","choice","options"):
                        np.testing.assert_array_equal(data[k],water[k])
                publish(p,costs=out,options=options,ref=reference,last=cuts,day=data["day"],member=data["member"])
            print(seed,stage,world,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,required=True,choices=range(10,15))
    a=p.parse_args()
    path=a.root/PROJECT/f"s{a.seed}"
    path.mkdir(exist_ok=True,parents=True)
    with (path/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(a.root,a.seed)
