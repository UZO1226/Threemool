"""Replay symmetric, volume-matched transfers between two aeration stages."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e1287'))
from replay import Dynamics, models, root

OUT=Path(os.getenv('E1302_OUT',root/'e1302'))
ARMS=('L','U','H','R')


def schedules(zone):
    uniform=.982*zone
    front=zone[...,:2].sum(-1,keepdims=True)
    aerobic=zone[...,2:].sum(-1,keepdims=True)
    shift=.018*np.minimum(front,aerobic)
    ratios=[np.divide(shift,total,out=np.zeros_like(shift),where=total>0)
            for total in (front,aerobic)]
    transfer=np.concatenate((-zone[...,:2]*ratios[0],zone[...,2:]*ratios[1]),axis=-1)
    flows=np.stack([zone,uniform,uniform+transfer,uniform-transfer])
    np.testing.assert_allclose(flows[1:].sum(-1),np.broadcast_to(uniform.sum(-1),flows[1:].shape[:-1]),atol=1e-9,rtol=0)
    assert (flows[1:]>=.964*zone-1e-9).all() and (flows[1:]<=zone+1e-9).all()
    np.testing.assert_allclose((flows[2]+flows[3])/2,uniform,atol=1e-12,rtol=1e-14)
    return flows


def simulate(model,smoke):
    sl=slice(0,1) if smoke else slice(None)
    with np.load(root/'e1287/inputs.npz') as z:
        days,blocks,state,exo,zone=[z[k][sl] for k in ('days','blocks','state','exo','zone')]
    with np.load(root/f'e1287/{model}.npz') as z:
        np.testing.assert_array_equal(z['days'][sl],days)
        residual_reference=z['factual'][sl]
    flows=schedules(zone[:,:95])
    arm,day,member=np.indices((4,len(days),5)).reshape(3,-1)
    current=state[day,0].copy()
    previous=zone[day,0]
    path=np.zeros((len(current),95,5))
    dyn=Dynamics(models[model])
    for t in range(95):
        air=flows[arm,day,t]
        step=dyn.step(current,exo[day,t],air,previous,member)
        current=np.maximum(0,state[day,t+1]+(step-residual_reference[day,member,t]))
        path[:,t]=current
        previous=air
    states=path.reshape(4,len(days),5,95,5)
    np.testing.assert_allclose(states[0],np.repeat(state[:,None,1:96],5,axis=1),rtol=0,atol=1e-9)
    with np.load(root/f'e1288/{model}.npz') as z:
        assert z['arms'][0]=='uniform'
        np.testing.assert_array_equal(z['days'][sl],days)
        np.testing.assert_allclose(states[1],z['states'][0,sl],rtol=0,atol=1e-9)
    if not smoke:
        with (OUT/f'{model}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,states=states,flows=flows)


def report():
    daily=[]; effects=[]; stage=[]
    for model in models:
        with np.load(OUT/f'{model}.npz') as z:
            days,blocks,q,flow=[z[k] for k in ('days','blocks','states','flows')]
        minutes=np.stack([(q[...,0]>4).sum((2,3)),(q[...,2:].max(-1)>2).sum((2,3))],axis=-1)*3
        volumes=.25*flow.sum(2)
        rng=np.random.default_rng(0)
        draws=np.column_stack([rng.choice(g,(3000,len(g))) for block in np.unique(blocks)
                               for g in [np.flatnonzero(blocks==block)]])
        for a,name in enumerate(ARMS):
            for d,key in enumerate(days):
                daily.append((model,name,key,volumes[a,d].sum(),*minutes[a,d]))
                if model=='legacy':
                    stage.append((key,name,*volumes[a,d],100*(volumes[a,d,2:]-volumes[1,d,2:]).sum()/volumes[0,d].sum()))
        for a,b in ((2,0),(2,1),(2,3),(1,0),(3,0)):
            delta=minutes[a]-minutes[b]
            ci=np.percentile(delta[draws].mean(1),[2.5,97.5],axis=0)
            for j,k in enumerate(('nh4','max_do')):
                effects.append((model,ARMS[a],ARMS[b],k,delta[:,j].mean(),*ci[:,j]))
    tab=pd.DataFrame(effects,columns='model arm comparator metric delta lo hi'.split())
    tab.to_csv(OUT/'effects.csv',index=False,mode='x')
    pd.DataFrame(daily,columns='model arm day volume nh4 max_do'.split()).to_csv(OUT/'daily.csv',index=False,mode='x')
    pd.DataFrame(stage,columns='day arm z1 z2 z3 z4 z5 aerobic_shift_from_uniform_pct_record'.split()).to_csv(OUT/'stage.csv',index=False,mode='x')
    print(tab.to_string(index=False))


if __name__=='__main__':
    test=np.array([[0.,0.,1.,2.,3.],[10.,10.,10.,20.,10.]])
    case=schedules(test)
    np.testing.assert_array_equal(case[1,0],case[2,0])
    np.testing.assert_allclose(case[2,1],[9.64,9.64,9.91,19.82,9.91])
    if sys.argv[1]=='report': report()
    else: simulate(sys.argv[1],sys.argv[2:]==['smoke'])
