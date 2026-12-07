"""Compare three feedback trajectories from the same observed alarm and control history."""
from copy import copy
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'e1276'))
from paired import base,gate,root
out=Path(os.environ.get('E1277_OUT',root/'e1277'))


def rollout(parent,original,rows,t,lim,shield):
    n=len(rows)
    idx=np.tile(rows,3)
    env=copy(parent)
    env.x={k:v[idx] for k,v in parent.x.items()}
    for key in ('member','state','prev_zone','prev_air'):
        setattr(env,key,getattr(parent,key)[idx].copy())
    env.episodes=[parent.episodes[i] for i in idx]
    obs=env.obs()
    before,last=original[idx,t-2,0],original[idx,t-1,0]
    past=original[idx,t-2,1].astype(np.float32).astype(float)
    prev_target=np.where((t>24)&(original[idx,t-1,6]==0),3.35,3.2)
    pi=base.MeasurementPI(env,3.2,4000.,1600.)
    pi.air=original[idx,t-1,5].copy()
    pi.e=past-prev_target
    pi.previous_target=prev_target
    trace=[]
    for step in range(12):
        now=obs[:,0].astype(float)
        inside=24<=env.t<88
        restore=inside & gate(now,past,last,lim,'reachable')
        if step<4:
            restore[n:]=False
        pi.sp=np.where(inside & ~restore,3.35,3.2)
        action=pi(obs)
        if step<4:
            hi=base.apply_limits(np.full(n,lim[1]),lim,last[2*n:],before[2*n:])
            action[2*n:]=hi/9000*2-1
        requested,_=shield(obs,action,base.guard_view(env,-1))
        command=(np.clip(requested.astype(float),-1,1)+1)*4500
        applied=base.apply_limits(command,lim,last,before)
        proposal=pi.air.copy()
        pi.air=base.corrected(proposal,applied,command)
        before,last,past=last,applied,now
        obs=base.advance(env,applied)
        trace.append(np.column_stack((applied,env.state[:,0],env.state[:,2:].max(1),
                                      command,proposal,pi.air,restore,(action+1)*4500)))
    tr=np.stack(trace,axis=1).reshape(3,n,12,8)
    np.testing.assert_array_equal(tr[0,:,:,:7],original[rows,t:t+12])
    assert np.isfinite(tr).all()
    return tr


@torch.no_grad()
def run(world,smoke=False):
    base.experiment.initialize()
    with np.load(root/'e1275'/f'{world}_reachable.npz') as z:
        original,days,limits=z['trace'],z['day'],z['limits']
    with np.load(root/'e1276'/f'{world}.npz') as z:
        keys=z['keys']
        old=z['paths']
        scores=z['scores'][:,3]
        np.testing.assert_array_equal(days,z['days'])
    np.testing.assert_array_equal(days,base.dates()[0][23:])
    if smoke:
        days=days[:3]
    keep=(keys[:,0]<len(days)*5)&(keys[:,1]<=83)
    keys,old,scores=keys[keep],old[:,keep],scores[keep]
    assert np.all(np.diff(keys[:,1])>=0)
    env,obs=base.env_for(world,days)
    shield=base.experiment.ctl.brake(base.experiment.shield_model)
    assert shield.bias is None and shield.do_bias is None
    chunks=[]
    for t in range(84):
        selected=keys[:,1]==t
        if selected.any():
            rows=keys[selected,0]
            assert (obs[rows,0]<4).all() and original[rows,t,6].all()
            part=rollout(env,original,rows,t,limits,shield)
            np.testing.assert_array_equal(part[:2,:,:4,:7],old[:,selected])
            chunks.append(part)
        obs=base.advance(env,original[:len(obs),t,0])
        np.testing.assert_array_equal(env.state[:,0],original[:len(obs),t,1])
    paths=np.concatenate(chunks,axis=1)
    if not smoke:
        with (out/f'{world}.npz').open('xb') as f:
            np.savez_compressed(f,keys=keys,days=days,paths=paths,score=scores,limits=limits)
    print(world,len(keys),'starts, all archived 4-step pairs and 12-step P paths exact',flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['smoke']:
        run('v11',True)
    elif len(sys.argv)==2:
        run(sys.argv[1])
    else:
        out.mkdir(exist_ok=False)
        with ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(subprocess.run,[sys.executable,__file__,w],check=True) for w in base.worlds]
            for job in jobs:
                job.result()
