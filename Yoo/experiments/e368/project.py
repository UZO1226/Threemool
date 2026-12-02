"""Choose recovery feedback from two 90-minute closed-loop predictions."""
import argparse
import fcntl
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("check_water",HERE.parent/"e359/quality.py")
quality=importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)
pi=quality.pi
PROJECT="e368_project_recovery"


def costs(traces):
    # Accept (..., steps, air/NH4/maxDO).
    air,nh,oxygen=np.moveaxis(traces,-1,0)
    return np.stack((air.sum(axis=-1)*.25,(nh>4).sum(axis=-1)*15,
                     (oxygen>2).sum(axis=-1)*15,nh.mean(axis=-1)),axis=-1)


def choose(values):
    delta=values[:,1]-values[:,0]
    return (delta[:,0]<0)&(delta[:,1:]<=[0.,0.,.05]).all(axis=1)


def project(agent,dyn,guard,obs,exo,frac,prev_zone,flow_pair):
    n=len(obs)
    # All scenarios start at the same measured state with the same shielded first delivery.
    copies=2*dyn.n_members
    member=np.tile(np.arange(dyn.n_members),n*2)
    enabled=np.tile(np.repeat([False,True],dyn.n_members),n)
    predicted=np.repeat(obs,copies,axis=0)
    exo=np.repeat(exo,copies,axis=0)
    frac=np.repeat(frac,copies,axis=0)
    previous_zone=np.repeat(prev_zone,copies,axis=0)
    context=SimpleNamespace(t=0,x={"exo":exo[:,None],"frac":frac[:,None]},member=member)
    flow=np.repeat(flow_pair.ravel(),dyn.n_members)
    series=[]
    for ahead in range(6):
        nh=predicted[:,0].astype(float)
        if ahead:
            context.prev_air=previous_flow
            context.prev_zone=previous_zone
            context.state=predicted[:,:5].astype(float)
            actor=agent.act_det(predicted)[:,0]
            command,_=guard(predicted,actor,context)
            base=pi.old.action_to_air(command)
            wanted=pi.limits(base,pi.pi_target(previous_flow,nh,previous_nh),"both")
            allowed=enabled & (wanted!=base)
            proposed=actor.copy()
            proposed[allowed]=pi.request_for(wanted[allowed],base[allowed],actor.dtype)
            alternate,_=guard(predicted,proposed,context)
            candidate=pi.old.action_to_air(alternate)
            take=allowed & pi.inside(candidate-base,wanted-base)
            flow=np.where(take,candidate,base)
        zone=frac*flow[:,None]
        next_state=quality.forecast(dyn,predicted[:,:5],exo,zone,previous_zone)
        series.append(np.column_stack((flow,next_state[:,0],next_state[:,2:].max(axis=1))))
        previous_nh,previous_flow,previous_zone=nh,flow,zone
        predicted[:,:5]=next_state
        predicted[:,-1]=flow/pi.AIR_MAX
    result=np.stack(series,axis=1).reshape(n,2,dyn.n_members,6,3)
    np.testing.assert_array_equal(result[:,:,:,0,0],np.broadcast_to(flow_pair[:,:,None],(n,2,dyn.n_members)))
    np.testing.assert_array_equal(result[:,:,:,0,:],np.repeat(result[:,:,:1,0,:],dyn.n_members,axis=2))
    return result


def run(root,seed):
    study=pi.HistoricalStudy(seed,root/PROJECT)
    dyn=quality.observer(root)
    assert dyn.n_members==5
    pi.calendar_windows(study,("fit","check"))
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in ("fit","check"):
            dates=study.dates[stage]
            for world in pi.WORLDS:
                cell=Path(f"s{seed}")/stage/world
                archive=root/"e325_overnight"/cell
                with np.load(archive/"interleaved.npz") as f:
                    day,member,codes=(f[k] for k in ("day","member","code"))
                    np.testing.assert_array_equal(day,np.repeat(dates,5))
                with np.load(archive/"neutral.npz") as off, np.load(root/"e363_recovery_only"/cell/"recovery.npz") as on:
                    for f in (off,on):
                        np.testing.assert_array_equal(f["day"],day)
                        np.testing.assert_array_equal(f["member"],member)
                    np.testing.assert_array_equal(on["code"],codes)
                    reference=np.stack((np.stack([off[k] for k in pi.KEYS],axis=-1),on["trace"]),axis=1)
                end=np.where(codes>0,6*((codes-1)//3)+12,120)
                active=codes>0
                dest=root/PROJECT/cell/"projection.npz"
                if dest.exists():
                    with np.load(dest) as f:
                        for k,val in (("day",day),("member",member),("code",codes)):
                            np.testing.assert_array_equal(f[k],val)
                        predicted,trace,selected=f["predicted"],f["trace"],f["selected"]
                else:
                    guard=pi.recovery_brake(study.forecast)
                    env=study.envs[world]
                    predicted=np.full((len(day),2,dyn.n_members,6,3),np.nan)
                    selected=np.zeros(len(day),bool)
                    def switch(t,obs,history,base,goal,candidate,allowed):
                        rows=np.flatnonzero(t==end)
                        if len(rows):
                            assert env.t==t<95
                            pair=np.column_stack((base,np.where(allowed,candidate,base)))[rows]
                            predicted[rows]=project(study.agent,dyn,guard,obs[rows],env.x["exo"][rows,t],
                                                    env.x["frac"][rows,t],env.prev_zone[rows],pair)
                            selected[rows]=choose(costs(predicted[rows]).mean(axis=2))
                        return selected
                    trace,_=pi.simulate(study,world,dates,codes,"both",initial_pulse=False,recovery_switch=switch)
                assert np.isfinite(predicted[active]).all() and np.isnan(predicted[~active]).all()
                np.testing.assert_array_equal(selected[active],choose(costs(predicted[active]).mean(axis=2)))
                assert not selected[~active].any()
                idx=np.flatnonzero(active)
                real=reference[idx,:,end[idx],0]
                np.testing.assert_array_equal(predicted[idx,:,:,0,0],np.repeat(real[:,:,None],5,axis=2))
                np.testing.assert_array_equal(trace,reference[np.arange(len(day)),selected.astype(int)])
                dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists():
                    pi.publish(dest,day=day,member=member,code=codes,predicted=predicted,trace=trace,selected=selected)
                print(seed,stage,world,"verified",int(selected.sum()),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("seed",type=int,choices=range(10,15))
    args=parser.parse_args()
    run(args.root,args.seed)
