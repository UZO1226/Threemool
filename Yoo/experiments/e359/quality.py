"""Compare observed-state prediction and a nondeployable exact one-step veto."""
import argparse
import fcntl
import importlib.util
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("bounded_pi",HERE.parent/"e358/feedback.py")
pi=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pi)
from feedback import forecast, observer
from profiles import copy_env

PROJECT="e359_one_step_pi"
ARMS=("forecast","exact")


def waters(state):
    return np.column_stack((state[:,0],state[:,2:].max(axis=1)))


def accept(base,other):
    return (((other[:,0]<=4.)|(base[:,0]>4.)) & ((other[:,1]<=2.)|(base[:,1]>2.))
            & (other[:,0]<=base[:,0]+.05))


def simulate(study,world,dates,codes,model,mode):
    log=np.full((len(codes),120,8),np.nan)
    def check(t,env,obs,base,candidate,proposed):
        selected=proposed.copy()
        uses=np.flatnonzero(proposed)
        # The online observer sees identical measured inputs for both options.
        ix=np.tile(uses,2)
        actions=np.r_[base[uses],candidate[uses]]
        flow=pi.old.action_to_air(actions)
        prediction=forecast(model,obs[ix,:5],env.x["exo"][ix,env.t],
                            env.x["frac"][ix,env.t]*flow[:,None],env.prev_zone[ix])
        pred_base,pred_other=np.split(waters(prediction),2)
        if mode=="forecast":
            selected[uses]=accept(pred_base,pred_other)
        # The cloned plant uses the original batch to reproduce the main environment's precision.
        true=[]
        for actions in (base,candidate):
            branch=copy_env(env)
            branch.step(actions)
            true.append(waters(branch.state[uses]))
        if mode=="exact":
            selected[uses]=accept(*true)
        log[uses,t]=np.column_stack((pred_base,pred_other,*true))
        return selected
    trace,audit=pi.simulate(study,world,dates,codes,"both",check_candidate=check)
    return trace,audit,log


def verify(trace,audit,log,codes,primary,original,mode):
    assert trace.shape==audit.shape==primary.shape==original.shape==(60,120,3)
    assert np.isfinite(trace).all() and log.shape==(60,120,8)
    tested=np.isfinite(log[:,:,0])
    assert np.isfinite(log[tested]).all() and np.isnan(log[~tested]).all()
    end=np.where(codes>0,6*((codes-1)//3)+12,120)
    post=np.arange(120)>=end[:,None]
    assert np.isfinite(audit[post]).all() and np.isnan(audit[~post]).all()
    np.testing.assert_array_equal(trace[~post],original[~post])
    base,goal,other=audit.transpose(2,0,1)
    wanted=pi.limits(base,goal,"both")
    np.testing.assert_array_equal(tested,post & pi.inside(other-base,wanted-base))
    v=log[tested]
    offset=0 if mode=="forecast" else 4
    ref_n,ref_o,new_n,new_o=v[:,offset:offset+4].T
    permitted=((new_n>4.)<=(ref_n>4.)) & ((new_o>2.)<=(ref_o>2.)) & (new_n-ref_n<=.05)
    chosen=np.zeros_like(tested)
    chosen[tested]=permitted
    np.testing.assert_array_equal(trace[:,:,0][post],np.where(chosen,other,base)[post])
    np.testing.assert_array_equal(trace[tested][:,1:],np.where(permitted[:,None],v[:,6:],v[:,4:6]))
    rejected=tested & ~chosen
    first=np.where(rejected.any(axis=1),rejected.argmax(axis=1),120)
    common=np.arange(120)<first[:,None]
    np.testing.assert_array_equal(trace[common],primary[common])
    i=np.flatnonzero(first<120)
    np.testing.assert_array_equal(primary[i,first[i],0],other[i,first[i]])


def run(root,seed,stages):
    np.testing.assert_array_equal(accept(np.array([[4.,2.],[4.1,2.1],[3.,1.]]),
        np.array([[4.001,2.],[4.11,2.12],[3.051,1.]])),[False,True,False])
    study=pi.HistoricalStudy(seed,root/PROJECT)
    model=observer(root)
    pi.calendar_windows(study,stages)
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in stages:
            dates=study.dates[stage]
            for world in pi.WORLDS:
                cell=Path(f"s{seed}")/stage/world
                with np.load(root/pi.PROJECT/cell/"both.npz") as ref, np.load(root/"e325_overnight"/cell/"interleaved.npz") as old:
                    day,member,codes=(ref[k] for k in ("day","member","code"))
                    np.testing.assert_array_equal(day,np.repeat(dates,5))
                    np.testing.assert_array_equal(member,np.tile(np.arange(5),len(dates)))
                    for k in ("day","member","code"):
                        np.testing.assert_array_equal(ref[k],old[k])
                    primary=ref["trace"]
                    original=np.stack([old[k] for k in pi.KEYS],axis=-1)
                folder=study.out/stage/world
                folder.mkdir(parents=True,exist_ok=True)
                for mode in ARMS:
                    dest=folder/(mode+".npz")
                    if dest.exists():
                        with np.load(dest) as f:
                            for k,v in (("day",day),("member",member),("code",codes)):
                                np.testing.assert_array_equal(f[k],v)
                            trace,audit,log=(f[k] for k in ("trace","audit","quality"))
                    else:
                        trace,audit,log=simulate(study,world,dates,codes,model,mode)
                    verify(trace,audit,log,codes,primary,original,mode)
                    if not dest.exists():
                        pi.publish(dest,day=day,member=member,code=codes,trace=trace,audit=audit,quality=log)
                    print(seed,stage,world,mode,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("stages",nargs="*",default=["fit","check"])
    args=p.parse_args()
    run(args.root,args.seed,args.stages)
