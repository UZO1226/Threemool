"""Compare guarded and unrestricted one-step ensemble action selection."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e1287'))
from replay import Dynamics, models, root

out=Path(os.getenv('E1310_OUT',root/'e1310'))
arms=['A','G','P','L','U','H']
menu_names=['H','R','J1','J2','J3']


def menu(raw,h,r):
    flows=[h,r]
    for j in (2,3,4):
        other=raw.copy()
        other[...,j]=0
        total=other.sum(-1)
        shift=.018*np.minimum(raw[...,j],total)
        fraction=np.divide(shift,total,out=np.zeros_like(shift),where=total>0)
        air=.982*raw+other*fraction[...,None]
        air[...,j]-=shift
        flows.append(air)
    flows=np.stack(flows)
    np.testing.assert_allclose(flows.sum(-1),np.broadcast_to(.982*raw.sum(-1),flows.shape[:-1]),rtol=0,atol=1e-9)
    assert (flows>=.964*raw-1e-9).all() and (flows<=raw+1e-9).all()
    return flows


def forecasts(planner,cur,exo,prev,candidates,held):
    # Each case uses the four remaining members in ascending index order.
    n=len(cur)
    other=np.array([[j for j in range(5) if j!=m] for m in range(5)])
    case,action,k=np.indices((n,5,4)).reshape(3,-1)
    q=planner.step(cur[case],exo[case],candidates[case,action],prev[case],
                   other[held[case],k]).reshape(n,5,4,5)
    return np.stack((q[...,0].mean(2),q[...,2:].max(-1).mean(2)),axis=-1)


def choose(scores):
    ok=scores[...,0]<=scores[:,:1,0]
    return np.where(ok,scores[...,1],np.inf).argmin(1)


def simulate(name,smoke):
    take=slice(0,1) if smoke else slice(None)
    with np.load(root/'e1287/inputs.npz') as z:
        days,blocks,state,exo,raw=[z[k][take] for k in ['days','blocks','state','exo','zone']]
    with np.load(root/f'e1287/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][take],days)
        factual=z['factual'][take]
    with np.load(root/f'e1302/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][take],days)
        h,r=z['flows'][2:4,take]
    with np.load(root/f'e1307/{name}.npz') as z:
        x=z['states'][0,take]; xr=z['use_r'][0,take]
        np.testing.assert_array_equal(z['days'][take],days)
    with np.load(root/f'e1308/{name}.npz') as z:
        p=z['states'][1,take]
        np.testing.assert_array_equal(z['days'][take],days)
    flows=menu(raw[:,:95],h,r)
    planner=Dynamics(models['mapped'])
    evaluator=Dynamics(models[name])
    shape=(4,len(days),5)
    arm,d,m=np.indices(shape).reshape(3,-1)
    cur=state[d,0];last=cur;previous=raw[d,0]
    paths=np.empty((*shape[:1],*x.shape))
    choices=np.empty((*shape,95),np.int8)
    scores=np.full((*shape,95,5,2),np.nan)
    alarms=np.empty((*shape,95),bool)
    for t in range(95):
        trend=np.maximum(cur[:,2:],2*cur[:,2:]-last[:,2:])
        gate=cur[:,0]<=4
        alarm=gate&(trend.max(1)>2)
        active=((arm==0)&gate)|((arm==1)&alarm)|((arm==3)&gate&(cur[:,2:].max(1)<=2))
        picked=np.zeros(len(cur),np.int8)
        stock=np.full((len(cur),5,2),np.nan)
        if active.any():
            ix=np.flatnonzero(active)
            stock[ix]=forecasts(planner,cur[ix],exo[d[ix],t],previous[ix],
                                flows[:,d[ix],t].transpose(1,0,2),m[ix])
            picked[ix]=choose(stock[ix])
        loc=(arm==2)&alarm
        picked[loc]=trend[loc].argmax(1)+2
        choices[...,t]=picked.reshape(shape)
        scores[...,t,:,:]=stock.reshape(*shape,5,2)
        alarms[...,t]=alarm.reshape(shape)
        # Fourth path carries X forward under its archived actions, independently of its shadow choices.
        bx=arm==3
        actual=picked.copy()
        actual[bx]=xr[d[bx],m[bx],t]
        air=flows[actual,d,t]
        pred=evaluator.step(cur,exo[d,t],air,previous,m)
        nxt=np.maximum(0,state[d,t+1]+(pred-factual[d,m,t]))
        paths[...,t,:]=nxt.reshape(*shape,5)
        last,cur,previous=cur,nxt,air
    np.testing.assert_array_equal(paths[2],p)
    np.testing.assert_array_equal(paths[3],x)
    assert np.isfinite(paths).all()
    if not smoke:
        with (out/f'{name}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,arms=['A','G','P','X'],menu=menu_names,
                                states=paths,choices=choices,scores=scores,alarms=alarms)
    print(name,len(days),'dates archived P and X and air checks passed',flush=True)


def report():
    daily=[]; effects=[]; shadow=[]
    with np.load(root/'e1287/inputs.npz') as z: raw=z['zone'][:,:95]; init=z['state'][:,0]
    for name in models:
        with np.load(out/f'{name}.npz') as z:
            days,blocks,q,cmd,alarm=[z[k] for k in ('days','blocks','states','choices','alarms')]
        with np.load(root/f'e1302/{name}.npz') as z: base=z['states'][:3]
        with np.load(root/f'e1308/{name}.npz') as z: alt=z['shadow']
        paths=np.concatenate((q[:3],base))
        minutes=15*np.stack([(paths[...,0]>4).sum(3),(paths[...,2:]>2).any(-1).sum(3)],-1).mean(2)
        volume=raw.sum((1,2))*.25
        for a,label in enumerate(arms):
            for d,date in enumerate(days):
                daily.append([name,label,date,volume[d]*(1 if label=='L' else .982),*minutes[a,d]])
        rng=np.random.default_rng(0)
        draws=np.column_stack([rng.choice(g,(3000,len(g))) for k in np.unique(blocks)
                               for g in [np.flatnonzero(blocks==k)]])
        for a,b in [('A','L'),('A','U'),('G','P'),('A','G'),('A','H')]:
            v=minutes[arms.index(a)]-minutes[arms.index(b)]
            ci=np.percentile(v[draws].mean(1),[2.5,97.5],axis=0)
            for j,k in enumerate(['nh4','max_do']):
                effects.append([name,a,b,k,v[:,j].mean(),*ci[:,j]])
        x=q[3]
        first=np.broadcast_to(init[:,None,None],x[:,:,:1].shape)
        cur=np.concatenate((first,x[:,:,:-1]),axis=2)
        old=np.concatenate((first,cur[:,:,:-1]),axis=2)
        eligible=(cur[...,0]<=4)&(cur[...,2:]<=2).all(-1)
        highs=np.concatenate((x[None],alt))[...,2:].max(-1)>2
        score=np.maximum(cur[...,2:],2*cur[...,2:]-old[...,2:])
        p=(2+score.argmax(-1))*alarm[3]
        for label,code in [('A',cmd[3]),('G',cmd[3]*alarm[3]),('P',p),('oracle',highs.argmin(0))]:
            hi=np.take_along_axis(highs,code[None],axis=0)[0]
            for d,date in enumerate(days):
                mask=eligible[d]; original=highs[0,d]; after=hi[d]
                shadow.append([name,label,date,mask.sum(),(mask&original).sum(),(mask&original&~after).sum(),
                               (mask&~original&after).sum(),(mask&(code[d]!=0)).sum()])
    for file,rows,cols in [('daily',daily,'model arm day volume nh4 max_do'),('effects',effects,'model arm base metric delta lo hi'),
                           ('shadow',shadow,'model rule day eligible crossings prevented induced non_h')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(out/f'{file}.csv',index=False,mode='x')


if __name__=='__main__':
    example=np.array([[[2,3],[3,1],[2,2],[1,2],[2,3]],[[1,1]]*5])
    np.testing.assert_array_equal(choose(example),[2,0])
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=[*models,'report'])
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.command=='report':report()
    else:simulate(args.command,args.smoke)
