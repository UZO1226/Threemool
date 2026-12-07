"""Evaluate targeted cuts within the original zone and total airflow limits."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e1287'))
from replay import Dynamics, models, root

out=Path(os.getenv('E1308_OUT',root/'e1308'))
arms=['T','P','F','L','U']
candidates=['H','R','J1','J2','J3']


def focused(zone,j):
    others=zone.copy()
    others[...,j]=0
    total=others.sum(-1)
    shift=.018*np.minimum(zone[...,j],total)
    fraction=np.divide(shift,total,out=np.zeros_like(shift),where=total>0)
    air=.982*zone+others*fraction[...,None]
    air[...,j]-=shift
    return air


def sensor_rule(cur,last):
    score=np.maximum(cur[...,2:],2*cur[...,2:]-last[...,2:])
    return (cur[...,0]<=4)&(score.max(-1)>2), 2+score.argmax(-1)


def simulate(name,smoke):
    take=slice(0,1) if smoke else slice(None)
    with np.load(root/'e1287/inputs.npz') as z:
        days,blocks,state,exo,zone=[z[k][take] for k in ('days','blocks','state','exo','zone')]
    with np.load(root/f'e1287/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][take],days)
        factual=z['factual'][take]
    with np.load(root/f'e1302/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][take],days)
        h,r=z['flows'][2:4,take]
    with np.load(root/f'e1307/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][take],days)
        x,arch_t=z['states'][:2,take]
        reverse_x=z['use_r'][0,take]
        arch_r=z['shadow'][take]
    raw=zone[:,:95]
    menu=np.stack([h,r,*[focused(raw,j) for j in (2,3,4)]])
    np.testing.assert_allclose(menu.sum(-1),np.broadcast_to(.982*raw.sum(-1),menu.shape[:-1]),atol=1e-9,rtol=0)
    assert (menu>=.964*raw-1e-9).all() and (menu<=raw+1e-9).all()
    dyn=Dynamics(models[name])
    # Three feedback paths plus four independent one-step branches along archived X.
    shape=(7,len(days),5)
    arm,day,member=np.indices(shape).reshape(3,-1)
    cur=state[day,0].copy()
    last=cur.copy()
    prev_air=zone[day,0].copy()
    path=np.empty((*shape,95,5))
    choices=np.empty((3,len(days),5,95),np.int8)
    branch=arm>=3
    for t in range(95):
        alarm,target=sensor_rule(cur,last)
        selection=np.where(alarm,np.choose(np.minimum(arm,2),[1,target,4]),0)
        selection[branch]=arm[branch]-2
        air=menu[selection,day,t]
        pred=dyn.step(cur,exo[day,t],air,prev_air,member)
        nxt=np.maximum(0,state[day,t+1]+(pred-factual[day,member,t]))
        path[...,t,:]=nxt.reshape(*shape,5)
        choices[...,t]=selection.reshape(shape)[:3]
        last,cur,prev_air=cur,nxt,air
        bd,bm=day[branch],member[branch]
        cur[branch]=x[bd,bm,t]
        prev_air[branch]=menu[reverse_x[bd,bm,t].astype(int),bd,t]
    np.testing.assert_array_equal(path[0],arch_t)
    np.testing.assert_array_equal(path[3],arch_r)
    assert np.isfinite(path).all()
    if not smoke:
        with (out/f'{name}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,arms=arms[:3],menu=candidates,
                                states=path[:3],choices=choices,shadow=path[3:])
    print(name,len(days),'dates: archived T and R reproduced and zone and total flows verified')


def report():
    daily,effects,capacity=[],[],[]
    with np.load(root/'e1287/inputs.npz') as z: start,zone=z['state'][:,0],z['zone'][:,:95]
    for name in models:
        with np.load(out/f'{name}.npz') as z: days,blocks,path,shadow=[z[k] for k in ('days','blocks','states','shadow')]
        with np.load(root/f'e1302/{name}.npz') as z: q=np.concatenate((path,z['states'][:2]))
        with np.load(root/f'e1307/{name}.npz') as z: x=z['states'][0]
        initial=np.broadcast_to(start[:,None,None],x[:,:,:1].shape)
        prev=np.concatenate((np.broadcast_to(initial,q[:,:,:,:1].shape),q[:,:,:,:-1]),axis=3)
        high=(q[...,2:]>2).any(-1)
        vals=np.stack([(q[...,0]>4).sum(3)*15,high.sum(3)*15,
                       (high & ~(prev[...,2:]>2).any(-1)).sum(3)],axis=-1).mean(2)
        metrics=['nh4_min','do_min','onsets']
        volume=.25*zone.sum((1,2))
        for a,label in enumerate(arms):
            for d,date in enumerate(days):
                daily.append([name,label,date,volume[d]*(1 if label=='L' else .982),*vals[a,d]])
        rng=np.random.default_rng(0)
        draws=np.column_stack([rng.choice(g,(3000,len(g))) for g in
                               (np.flatnonzero(blocks==b) for b in np.unique(blocks))])
        for arm,base in [('P','L'),('P','U'),('P','T'),('P','F'),('F','T')]:
            v=vals[arms.index(arm)]-vals[arms.index(base)]
            ci=np.percentile(v[draws].mean(1),[2.5,97.5],axis=0)
            for k,metric in enumerate(metrics):
                effects.append([name,arm,base,metric,v[:,k].mean(),*ci[:,k]])
        cur=np.concatenate((initial,x[:,:,:-1]),axis=2)
        last=np.concatenate((initial,cur[:,:,:-1]),axis=2)
        eligible=(cur[...,0]<=4)&(cur[...,2:]<=2).all(-1)
        h_high=(x[...,2:]>2).any(-1)
        alternatives=(shadow[...,2:]>2).any(-1)
        alarm,target=sensor_rule(cur,last)
        chosen=np.take_along_axis(alternatives,(target-1)[None],axis=0)[0]
        any_safe=h_high & alternatives.all(0)  # baseline H is also allowed
        labels=[*candidates[1:],'best_of_menu','sensor_P']
        for label,high_after in zip(labels,[*alternatives,any_safe,np.where(alarm,chosen,h_high)]):
            for d,date in enumerate(days):
                mask=eligible[d]; hit=mask&h_high[d]; after=high_after[d]
                capacity.append([name,label,date,mask.sum(),hit.sum(),(hit&~after).sum(),(mask&~h_high[d]&after).sum()])
    for file,rows,cols in [('daily',daily,'model arm day air_m3 nh4_min do_min onsets'),
                           ('effects',effects,'model arm base metric delta lo hi'),
                           ('capacity',capacity,'model action day eligible crossings prevented induced')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(out/f'{file}.csv',index=False,mode='x')


if __name__=='__main__':
    z=np.array([[0.,0.,5.,0.,0.],[1.,2.,0.,2.,1.]])
    for j in (2,3,4):
        np.testing.assert_allclose(focused(z,j).sum(-1),.982*z.sum(-1))
    np.testing.assert_allclose(focused(z,2),.982*z)
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=[*models,'report'])
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.command=='report': report()
    else: simulate(args.command,args.smoke)
