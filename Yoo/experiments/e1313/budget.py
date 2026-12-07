"""Compare online acceptance scores under a common quota for each action type."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from candidates import menu, forecasts, choose
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e1287'))
from replay import Dynamics, models, root

out=Path(os.getenv('E1313_OUT',root/'e1313'))
labels=('G','S','F')


class Budget:
    def __init__(self,n):
        self.rows=np.arange(n)
        self.count=np.zeros((n,5),int)
        self.used=np.zeros((n,5),bool)
        self.best=np.full((n,5),-np.inf)

    def step(self,proposal,value,fixed):
        ix=(self.rows,proposal)
        active=proposal!=0
        pos=self.count[ix]%5+1
        first=pos==1
        self.best[ix]=np.where(first,value,np.where(pos==2,np.maximum(self.best[ix],value),self.best[ix]))
        self.used[ix]=self.used[ix]&~first
        record=(pos>=3)&(value>self.best[ix])&~fixed
        take=active&~self.used[ix]&((pos==5)|record)
        self.used[ix]|=take
        self.count[ix]+=active
        return np.where(take,proposal,0)


def simulate(name,smoke):
    sel=slice(1) if smoke else slice(None)
    with np.load(root/'e1287/inputs.npz') as z:
        days,blocks,state,exo,zone=[z[k][sel] for k in ('days','blocks','state','exo','zone')]
    with np.load(root/f'e1302/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][sel],days)
        flows=menu(zone[:,:95],*z['flows'][2:4,sel])
    with np.load(root/f'e1287/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][sel],days)
        factual=z['factual'][sel]
    planner=Dynamics(models['mapped'])
    evaluator=Dynamics(models[name])
    shape=(3,len(days),5)
    arm,d,m=np.indices(shape).reshape(3,-1)
    budget=Budget(len(d))
    cur=state[d,0]
    old=zone[d,0]
    q=np.empty((*shape,95,5))
    choices=np.zeros((*shape,95),np.int8)
    proposals=np.zeros_like(choices)
    gains=np.full(choices.shape,np.nan)
    for t in range(95):
        ix=np.flatnonzero(cur[:,0]<=4)
        sug=np.zeros(len(d),np.int8)
        gain=np.full(len(d),np.nan)
        if len(ix):
            sc=forecasts(planner,cur[ix],exo[d[ix],t],old[ix],flows[:,d[ix],t].transpose(1,0,2),m[ix])
            sug[ix]=choose(sc)
            gain[ix]=sc[:,0,1]-sc[np.arange(len(ix)),sug[ix],1]
        code=budget.step(sug,np.where(arm==0,gain,cur[:,2:].max(-1)),arm==2)
        air=flows[code,d,t]
        pred=evaluator.step(cur,exo[d,t],air,old,m)
        cur=np.maximum(0,state[d,t+1]+(pred-factual[d,m,t]))
        old=air
        q[...,t,:]=cur.reshape(*shape,5)
        choices[...,t]=code.reshape(shape)
        proposals[...,t]=sug.reshape(shape)
        gains[...,t]=gain.reshape(shape)
    assert np.isfinite(q).all()
    for k in range(1,5):
        count=(proposals==k).sum(-1)
        accepted=(choices==k).sum(-1)
        assert ((accepted>=count//5)&(accepted<=(count+4)//5)).all()
    if not smoke:
        with (out/f'{name}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,arms=labels,states=q,choice=choices,proposal=proposals,gain=gains)
    print(name,len(days),'days; G/S/F counts',(choices!=0).sum((1,2,3)),flush=True)


def report():
    daily=[]; effects=[]; shadow=[]; usage=[]
    with np.load(root/'e1287/inputs.npz') as z:
        days,blocks,zone,initial=z['days'],z['blocks'],z['zone'],z['state'][:,0]
    rng=np.random.default_rng(0)
    draw=np.column_stack([rng.choice(g,(3000,len(g))) for b in np.unique(blocks) for g in [np.flatnonzero(blocks==b)]])
    def stats(v):
        return [v.mean(),*np.quantile(v[draw].mean(1),[.025,.975])]
    for name in models:
        with np.load(out/f'{name}.npz') as z:
            q,choice,prop=z['states'],z['choice'],z['proposal']
        with np.load(root/f'e1302/{name}.npz') as z: base=z['states'][:3]
        metrics={}
        for label,path in zip((*labels,'L','U','H'),[*q,*base]):
            v=3*np.stack([(path[...,0]>4).sum((1,2)),(path[...,2:]>2).any(-1).sum((1,2))],axis=-1)
            metrics[label]=v
            for d,date in enumerate(days):
                daily.append([name,label,date,*v[d],.25*zone[d,:95].sum()*(1 if label=='L' else .982)])
        for a,b in [('G','L'),('S','L'),('G','U'),('G','S'),('G','F'),('S','F'),('G','H'),('S','H')]:
            v=metrics[a]-metrics[b]
            for j,k in enumerate(('nh4','max_do')):effects.append([name,a,b,k,*stats(v[:,j])])
        for a,label in enumerate(labels):
            for k in range(1,5):
                n=(prop[a]==k).sum(-1)
                yes=(choice[a]==k).sum(-1)
                for d,date in enumerate(days):
                    full=(n[d]//5).sum()
                    usage.append([name,label,date,blocks[d],k,n[d].sum(),full,yes[d].sum()-full,yes[d].sum()])
        with np.load(root/f'e1310/{name}.npz') as z:
            x=z['states'][3]; sug=z['choices'][3]; sc=z['scores'][3,...,1]
        pre=np.concatenate([np.broadcast_to(initial[:,None,None,:],x[:,:,:1].shape),x[:,:,:-1]],axis=2)
        level=pre[...,2:].max(-1)
        gain=sc[...,0]-np.take_along_axis(sc,sug[...,None],axis=-1)[...,0]
        with np.load(root/f'e1308/{name}.npz') as z:
            high=np.concatenate([x[None],z['shadow']])[...,2:].max(-1)>2
        picked=np.choose(sug,high)
        complete=np.zeros(sug.shape,bool)
        for k in range(1,5):
            hit=sug==k
            complete|=hit&(hit.cumsum(-1)<=5*(hit.sum(-1,keepdims=True)//5))
        outcomes=[]
        for label in labels:
            budget=Budget(sug.shape[0]*sug.shape[1])
            score=gain if label=='G' else level
            take=np.zeros_like(complete)
            for t in range(sug.shape[-1]):
                cmd=budget.step(sug[:,:,t].flatten(),score[:,:,t].flatten(),np.full(len(budget.rows),label=='F'))
                take[:,:,t]=cmd.reshape(sug.shape[:2])!=0
            for k in range(1,5):
                hit=sug==k
                np.testing.assert_array_equal((take&complete&hit).sum(-1),hit.sum(-1)//5)
            net=[]
            for group,mask in [('full',complete),('tail',~complete)]:
                yes=take&mask
                saved=(yes&high[0]&~picked).sum((1,2))
                added=(yes&~high[0]&picked).sum((1,2))
                for d,date in enumerate(days):
                    shadow.append([name,label,group,date,(mask[d]&(sug[d]!=0)).sum(),yes[d].sum(),saved[d],added[d]])
                if group=='full':net=(saved-added)/5
            outcomes.append(net)
        effects.append([name,'G','S','shadow_net_full',*stats(outcomes[0]-outcomes[1])])
    for filename,rows,cols in [('daily',daily,'model arm day nh4 max_do air'),('effects',effects,'model arm base metric delta lo hi'),
                               ('usage',usage,'model arm day block code proposals complete_groups tail_accept accepted'),
                               ('shadow',shadow,'model arm group day proposals accepted prevented induced')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(out/f'{filename}.csv',index=False,mode='x')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=[*models,'report'])
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.mode=='report':report()
    else:simulate(args.mode,args.smoke)
