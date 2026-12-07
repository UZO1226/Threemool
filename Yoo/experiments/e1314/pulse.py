"""Plan a single deviation from uniform aeration and evaluate its delayed costs."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from candidates import menu
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e1287'))
from replay import Dynamics, models, root

out=Path(os.getenv('E1314_OUT',root/'e1314'))
arms=('P4','P1')
horizons=(4,1)


def violations(q):
    return np.stack((q[...,0]>4,q[...,2:].max(-1)>2),axis=-1)


def planning_cost(planner,state,exo,previous,air,uniform,held,steps):
    n,actions=air.shape[:2]
    case,k,j=np.indices((n,actions,4)).reshape(3,-1)
    member=j+(j>=held[case])
    cur=state[case]
    old=previous[case]
    flow=air[case,k]
    cost=np.zeros((n,actions,2),np.int8)
    for _ in range(steps):
        cur=planner.step(cur,exo[case],flow,old,member)
        cost+=violations(cur).reshape(n,actions,4,2).sum(2).astype(np.int8)
        old,flow=flow,uniform[case]
    return cost


def plan(planner,state,exo,previous,book,held,steps):
    costs=np.full((len(state),6,2),-1,np.int8)
    costs[:,:1]=planning_cost(planner,state,exo,previous,book[:,:1],book[:,0],held,steps)
    active=np.flatnonzero(costs[:,0].any(-1))
    code=np.zeros(len(state),np.int8)
    if len(active):
        i=active
        costs[i,1:]=planning_cost(planner,state[i],exo[i],previous[i],book[i,1:],book[i,0],held[i],steps)
        valid=(costs[i]<=costs[i,:1]).all(-1)
        code[i]=np.where(valid,costs[i].sum(-1),100).argmin(-1)
    return code,costs


def realized_pulse(evaluator,logged,exo,factual,flows,day,member,t,steps,state,previous,code):
    # Branch once, then return both branches to the actual future uniform flows.
    d=np.tile(day,2); m=np.tile(member,2)
    cur=np.tile(state,(2,1)); old=np.tile(previous,(2,1))
    k=np.concatenate([np.zeros_like(code),code])
    cost=np.zeros((len(d),2),np.int8)
    for s in range(t,t+steps):
        flow=flows[k if s==t else 0,d,s]
        pred=evaluator.step(cur,exo[d,s],flow,old,m)
        cur=np.maximum(0,logged[d,s+1]+(pred-factual[d,m,s]))
        cost+=violations(cur)
        old=flow
    return cost.reshape(2,len(day),2).transpose(1,0,2)


def simulate(name,smoke):
    sel=slice(1) if smoke else slice(None)
    with np.load(root/'e1287/inputs.npz') as z:
        days,blocks,state,exo,zone=[z[k][sel] for k in ('days','blocks','state','exo','zone')]
    with np.load(root/f'e1302/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][sel],days)
        flows=np.concatenate([.982*zone[None,:,:95],menu(zone[:,:95],*z['flows'][2:4,sel])])
    with np.load(root/f'e1287/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][sel],days)
        factual=z['factual'][sel]
    planner=Dynamics(models['mapped']); evaluator=Dynamics(models[name])
    d,m=np.indices((len(days),5)).reshape(2,-1)
    shape=(2,len(days),5,95)
    path=np.empty((*shape,5))
    choice=np.zeros(shape,np.int8)
    counts=np.empty((*shape,6,2),np.int8)
    realized=np.full((*shape,2,2),-1,np.int8)
    for a,h in enumerate(horizons):
        cur=state[d,0]; old=zone[d,0]
        for t in range(95):
            steps=min(h,95-t)
            book=flows[:,d,t].transpose(1,0,2)
            code,cost=plan(planner,cur,exo[d,t],old,book,m,steps)
            take=np.flatnonzero(code)
            if len(take):
                i=take
                realized[a,d[i],m[i],t]=realized_pulse(evaluator,state,exo,factual,flows,d[i],m[i],t,steps,
                                                         cur[i],old[i],code[i])
            flow=flows[code,d,t]
            pred=evaluator.step(cur,exo[d,t],flow,old,m)
            cur=np.maximum(0,state[d,t+1]+(pred-factual[d,m,t]))
            old=flow
            path[a,d,m,t]=cur
            choice[a,d,m,t]=code
            counts[a,d,m,t]=cost
        print(name,arms[a],len(days),'days;',np.count_nonzero(choice[a]),'nonuniform',flush=True)
    assert np.isfinite(path).all()
    if not smoke:
        with (out/f'{name}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,arms=arms,menu=['U','H','R','J1','J2','J3'],
                                states=path,choice=choice,costs=counts,realized=realized)


def report():
    daily=[]; effects=[]; pulses=[]
    with np.load(root/'e1287/inputs.npz') as z:
        days,blocks,zone=z['days'],z['blocks'],z['zone']
    gen=np.random.default_rng(0)
    draw=np.column_stack([gen.choice(g,(3000,len(g))) for b in np.unique(blocks) for g in [np.flatnonzero(blocks==b)]])
    for name in models:
        with np.load(out/f'{name}.npz') as z:
            q,cmd,actual=z['states'],z['choice'],z['realized']
        with np.load(root/f'e1302/{name}.npz') as z: base=z['states'][:2]
        metrics={}
        for label,path in zip((*arms,'L','U'),[*q,*base]):
            v=violations(path).sum((1,2))*3
            metrics[label]=v
            for d,date in enumerate(days):
                daily.append([name,label,date,*v[d],zone[d,:95].sum()*.25*(1 if label=='L' else .982)])
        for label,ref in [('P4','L'),('P4','U'),('P4','P1'),('P1','L'),('P1','U')]:
            delta=metrics[label]-metrics[ref]
            ci=np.quantile(delta[draw].mean(1),[.025,.975],axis=0)
            for j,k in enumerate(['nh4','max_do']):
                effects.append([name,label,ref,k,delta[:,j].mean(),*ci[:,j]])
        for a,label in enumerate(arms):
            for d,date in enumerate(days):
                take=cmd[a,d]!=0
                obs=actual[a,d][take]
                diff=obs[:,1]-obs[:,0]
                win=(diff<=0).all(1)&(diff<0).any(1)
                same=(diff==0).all(1)
                loss=(diff>0).any(1)
                assert (win|same|loss).all()
                pulses.append([name,label,date,take.sum(),win.sum(),same.sum(),loss.sum(),*diff.sum(0)])
    for file,rows,cols in [('daily',daily,'model arm day nh4 max_do air'),('effects',effects,'model arm base metric delta lo hi'),
                           ('pulses',pulses,'model arm day changed improved tied worsened nh4_steps max_do_steps')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(out/f'{file}.csv',index=False,mode='x')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=[*models,'report'])
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.mode=='report':report()
    else:simulate(args.mode,args.smoke)
