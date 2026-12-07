"""Replay threshold and Bernoulli acceptance using the frozen development models."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
from candidates import choose, forecasts, menu
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e1287'))
from replay import Dynamics, models, root

out=Path(os.getenv('E1311_OUT',root/'e1311'))


def simulate(name, smoke):
    dates=slice(0,1) if smoke else slice(None)
    with np.load(root/'e1287/inputs.npz') as z:
        days,blocks,state,exo,zone=[z[k][dates] for k in ('days','blocks','state','exo','zone')]
    with np.load(root/f'e1287/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][dates],days)
        factual=z['factual'][dates]
    with np.load(root/f'e1302/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][dates],days)
        flows=menu(zone[:,:95],*z['flows'][2:4,dates])
    planner=Dynamics(models['mapped'])
    evaluator=Dynamics(models[name])
    shape=(2,len(days),5)
    arm,day,member=np.indices(shape).reshape(3,-1)
    schedule=np.random.default_rng(311).random((len(days),95))<.18
    cur=state[day,0]
    previous=zone[day,0]
    q=np.empty((*shape,95,5))
    cmd=np.zeros((*shape,95),np.int8)
    propose=np.zeros_like(cmd)
    gain=np.full(cmd.shape,np.nan)
    for t in range(95):
        active=np.flatnonzero(cur[:,0]<=4)
        suggested=np.zeros(len(cur),np.int8)
        improvement=np.full(len(cur),np.nan)
        if len(active):
            scores=forecasts(planner,cur[active],exo[day[active],t],previous[active],
                             flows[:,day[active],t].transpose(1,0,2),member[active])
            sel=choose(scores)
            suggested[active]=sel
            improvement[active]=scores[:,0,1]-scores[np.arange(len(sel)),sel,1]
        take=np.where(arm==0,improvement>.01,schedule[day,t])
        action=np.where(take,suggested,0)
        air=flows[action,day,t]
        nxt=evaluator.step(cur,exo[day,t],air,previous,member)
        cur=np.maximum(0,state[day,t+1]+(nxt-factual[day,member,t]))
        previous=air
        q[...,t,:]=cur.reshape(*shape,5)
        cmd[...,t]=action.reshape(shape)
        propose[...,t]=suggested.reshape(shape)
        gain[...,t]=improvement.reshape(shape)
    assert np.isfinite(q).all()
    assert np.all(cmd[0][~(gain[0]>.01)]==0)
    assert np.all(cmd[1]==np.where(schedule[:,None,:],propose[1],0))
    if not smoke:
        with (out/f'{name}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,arms=['T','B'],states=q,choice=cmd,
                                proposal=propose,gain=gain,schedule=schedule)
    print(name,len(days),'days; non-H T/B',np.count_nonzero(cmd,axis=(1,2,3)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=list(models))
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    simulate(args.model,args.smoke)
