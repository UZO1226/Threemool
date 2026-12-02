"""Use observed ammonia and metered post-shield additions during closed-loop recovery."""
import argparse
import fcntl
import sys
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e333"))
from commands import HistoricalStudy, WORLDS, continue_env, factor, old, publish, recovery_brake, schedule
from overnight import calendar_windows
from darrow_env import AIR_MAX

ARMS=("repay","protect","uncapped")
PROJECT="e350_ammonia_recovery"
KEYS=("air","nh4","max_do")


def signals(nh,previous,oxygen,lead_steps=1):
    up=np.maximum(nh,nh+lead_steps*(nh-previous))>=4.
    return up & (oxygen<=2.),(nh<4.) & (nh<previous)


def use_alternative(up,down,delta,balance,arm):
    assert arm in ARMS
    keep_cut=down & (delta<0)
    if arm=="protect":
        keep_cut=np.zeros_like(down)
    if arm=="repay":
        keep_cut &= -delta<=balance
    return (up & (delta>0)) | keep_cut


def probe():
    up,down=signals(np.array([3.9,4.2,3.6,4.3]),np.array([3.7,4.3,3.8,4.]),np.array([2.,2.1,1.9,1.]))
    np.testing.assert_array_equal(up,[True,False,False,True])
    np.testing.assert_array_equal(down,[False,False,True,False])
    delta=np.array([5.,3.,-6.,0.])
    for available,decision in ((6.,True),(5.,False)):
        result=use_alternative(up,down,delta,np.full(4,available),"repay")
        np.testing.assert_array_equal(result,[True,False,decision,False])


@torch.no_grad()
def simulate(study,world,dates,codes,arm, *, inspect_candidates=None, lead_steps=1, boost_from_delivery=False):
    assert lead_steps in (1,3)
    env=study.envs[world]
    env.reset(old.all_episodes(dates,5))
    guard=recovery_brake(study.forecast)
    n=len(codes)
    ledger=np.full((n,120,4),np.nan)
    end=6*((codes-1)//3)+12
    balance=np.zeros(n)
    values=[]
    previous=env.obs()[:,0].astype(float)
    for t in range(120):
        if t==95:
            env=continue_env(env,study.days)
        obs=env.obs()
        nh=obs[:,0].astype(float)
        actor=study.agent.act_det(obs)[:,0]
        request=schedule(actor,factor(codes,t))
        command,_=guard(obs,request,env)
        post=(codes>0) & (t>=end)
        if post.any():
            np.testing.assert_array_equal(request[post],actor[post])
            base=old.action_to_air(command).copy()
            if inspect_candidates is not None:
                inspect_candidates(t,env,obs,actor,post,base)
            up,down=signals(nh,previous,obs[:,2:5].max(axis=1),lead_steps)
            up &= post
            down &= post
            if arm=="protect":
                down[:]=False
            alternative=request.copy()
            for m,k in ((up,1050),(down,950)):
                if m.any():
                    alternative[m]=old.scale(actor[m],k)
            if boost_from_delivery and up.any():
                # Preserve identical action coordinates where Park already passed the actor flow.
                replace=up & (old.action_to_air(actor)!=base)
                alternative[replace]=old.air_to_action(np.minimum(AIR_MAX,1.05*base[replace]))
            if (up|down).any():
                adjusted,_=guard(obs,alternative,env)
                other=old.action_to_air(adjusted)
                delta=.25*(other-base)
                selected=use_alternative(up,down,delta,balance,arm)
                command[selected]=adjusted[selected]
            else:
                other=base
            mark=up.astype(int)-down.astype(int)
        _,_,_,_,info=env.step(command)
        supplied=info["air"]
        np.testing.assert_array_equal(supplied,old.action_to_air(command))
        if post.any():
            balance[post]+=.25*(supplied[post]-base[post])
            ledger[post,t]=np.column_stack((mark,base,other,balance))[post]
        previous=nh
        values.append(np.column_stack((supplied,env.state[:,0],env.state[:,2:].max(axis=1))))
    return np.stack(values,axis=1),ledger


def verify(trace,ledger,codes,ref,arm,lead_steps=1):
    assert trace.shape==ref.shape==(60,120,3) and np.isfinite(trace).all()
    end=np.where(codes>0,6*((codes-1)//3)+12,120)
    post=np.arange(120)>=end[:,None]
    assert np.isfinite(ledger[post]).all() and np.isnan(ledger[~post]).all()
    np.testing.assert_array_equal(trace[~post],ref[~post])
    for i in np.flatnonzero(codes>0):
        t=end[i]
        nh=trace[i,t-1:-1,1].astype(np.float32).astype(float)
        prev=trace[i,t-2:-2,1].astype(np.float32).astype(float)
        do=trace[i,t-1:-1,2].astype(np.float32)
        up=((nh>=4.)|(nh+lead_steps*(nh-prev)>=4.)) & (do<=2.)
        down=(nh<4.) & (prev>nh) & (arm!="protect")
        sign,base,other,balance=ledger[i,t:].T
        np.testing.assert_array_equal(sign,up.astype(int)-down.astype(int))
        before=np.r_[0.,balance[:-1]]
        diff=.25*(other-base)
        valid=(up & (diff>0))|(down & (diff<0) & ((arm!="repay")|(-diff<=before)))
        actual=trace[i,t:,0]
        np.testing.assert_array_equal(actual,np.where(valid,other,base))
        np.testing.assert_allclose(balance,np.cumsum(.25*(actual-base)),atol=1e-9,rtol=0)
        if arm=="repay":
            assert (balance>=-1e-9).all()
        changed=np.flatnonzero(actual!=base)
        first=t+changed[0] if len(changed) else 120
        np.testing.assert_array_equal(trace[i,:first],ref[i,:first])


def run(root,seed):
    probe()
    study=HistoricalStudy(seed,root/PROJECT)
    calendar_windows(study,("fit","check"))
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in ("fit","check"):
            dates=study.dates[stage]
            for world in WORLDS:
                cell=Path(f"s{seed}")/stage/world
                with np.load(root/"e325_overnight"/cell/"interleaved.npz") as f:
                    day,member,codes=(f[k] for k in ("day","member","code"))
                    np.testing.assert_array_equal(day,np.repeat(dates,5))
                    np.testing.assert_array_equal(member,np.tile(np.arange(5),len(dates)))
                    ref=np.stack([f[k] for k in KEYS],axis=-1)
                folder=study.out/stage/world
                folder.mkdir(exist_ok=True,parents=True)
                for arm in ARMS:
                    dest=folder/(arm+".npz")
                    if dest.exists():
                        with np.load(dest) as f:
                            for k,v in (("day",day),("member",member),("code",codes)):
                                np.testing.assert_array_equal(f[k],v)
                            trace,ledger=f["trace"],f["ledger"]
                    else:
                        trace,ledger=simulate(study,world,dates,codes,arm)
                    verify(trace,ledger,codes,ref,arm)
                    if not dest.exists():
                        publish(dest,day=day,member=member,code=codes,trace=trace,ledger=ledger)
                    print(seed,stage,world,arm,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    run(args.root,args.seed)
