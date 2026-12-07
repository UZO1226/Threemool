"""Compare current DO priority with the frozen gain rule on developer replay days."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from candidates import menu, forecasts, choose
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e1287'))
from replay import Dynamics, models, root
out=Path(os.getenv('E1312_OUT',root/'e1312'))


def current(path,initial):
    first=np.broadcast_to(initial[:,None,None,:],path[:,:,:1].shape)
    return np.concatenate((first,path[:,:,:-1]),axis=2)


def calibrate(blocks,days,initial):
    with np.load(root/'e1311/mapped.npz') as z:
        np.testing.assert_array_equal(z['days'],days)
        np.testing.assert_array_equal(z['blocks'],blocks)
        level=current(z['states'][0],initial)[...,2:].max(-1)
        proposal=z['proposal'][0]
        action=z['choice'][0]
    cutoff=np.full((len(days),5),np.inf)
    counts=np.zeros((len(days),5,2),int)
    for b in np.unique(blocks):
        train=(blocks!=b)[:,None,None]
        for code in range(1,5):
            keep=train&(proposal==code)
            values=level[keep]
            n=len(values)
            k=np.count_nonzero(action[keep])
            if k:
                cutoff[blocks==b,code]=-np.inf if k==n else np.sort(values)[-k]
            counts[blocks==b,code]=[n,k]
    return cutoff,counts


def simulate(name,smoke):
    with np.load(root/'e1287/inputs.npz') as z:
        days,blocks,state,exo,zone=[z[k] for k in ('days','blocks','state','exo','zone')]
    cutoff,counts=calibrate(blocks,days,state[:,0])
    stop=1 if smoke else len(days)
    with np.load(root/f'e1287/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'],days)
        factual=z['factual'][:stop]
    with np.load(root/f'e1302/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'],days)
        flows=menu(zone[:stop,:95],*z['flows'][2:4,:stop])
    planner=Dynamics(models['mapped'])
    evaluator=Dynamics(models[name])
    d,m=np.indices((stop,5)).reshape(2,-1)
    cur=state[d,0]
    prev=zone[d,0]
    shape=(stop,5,95)
    paths=np.empty((*shape,5))
    proposal=np.zeros(shape,np.int8)
    choices=np.zeros_like(proposal)
    for t in range(95):
        eligible=np.flatnonzero(cur[:,0]<=4)
        sug=np.zeros(len(d),np.int8)
        if len(eligible):
            ix=eligible
            sc=forecasts(planner,cur[ix],exo[d[ix],t],prev[ix],
                         flows[:,d[ix],t].transpose(1,0,2),m[ix])
            sug[ix]=choose(sc)
        code=np.where(cur[:,2:].max(-1)>=cutoff[d,sug],sug,0)
        air=flows[code,d,t]
        nxt=evaluator.step(cur,exo[d,t],air,prev,m)
        cur=np.maximum(0,state[d,t+1]+(nxt-factual[d,m,t]))
        prev=air
        paths[:,:,t,:]=cur.reshape(stop,5,5)
        choices[:,:,t]=code.reshape(stop,5)
        proposal[:,:,t]=sug.reshape(stop,5)
    assert np.isfinite(paths).all()
    level=current(paths,state[:stop,0])[...,2:].max(-1)
    np.testing.assert_array_equal(choices,np.where(level>=cutoff[np.arange(stop)[:,None,None],proposal],proposal,0))
    if not smoke:
        with (out/f'{name}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,states=paths,choice=choices,proposal=proposal,
                                cutoff=cutoff,counts=counts)
    print(name,stop,'days; D commands',np.bincount(choices.flatten(),minlength=5))


def report():
    daily=[]; effects=[]; shadow=[]; folds=[]
    with np.load(root/'e1287/inputs.npz') as z:
        days,blocks,zone,state=[z[k] for k in ('days','blocks','zone','state')]
    rng=np.random.default_rng(0)
    draws=np.column_stack([rng.choice(g,(3000,len(g))) for b in np.unique(blocks) for g in [np.flatnonzero(blocks==b)]])
    def interval(v):
        return [v.mean(),*np.quantile(v[draws].mean(1),[.025,.975])]
    for name in models:
        with np.load(out/f'{name}.npz') as z:
            q,ch,cut,counts=[z[k] for k in ('states','choice','cutoff','counts')]
        if name=='mapped':
            for b in np.unique(blocks):
                d=np.flatnonzero(blocks==b)[0]
                for k in range(1,5): folds.append([b,k,*counts[d,k],cut[d,k]])
        with np.load(root/f'e1302/{name}.npz') as z: l,u,h=z['states'][:3]
        with np.load(root/f'e1311/{name}.npz') as z: gain_path=z['states'][0]
        levels={}
        for label,path in zip('DLUHT',[q,l,u,h,gain_path]):
            minutes=3*np.stack([(path[...,0]>4).sum((1,2)),(path[...,2:].max(-1)>2).sum((1,2))],-1)
            levels[label]=minutes
            for d,date in enumerate(days):
                daily.append([name,label,date,*minutes[d],.25*zone[d,:95].sum()*(1 if label=='L' else .982)])
        for a,b in [('D','L'),('D','U'),('D','H'),('T','D')]:
            for j,key in enumerate(('nh4','max_do')):
                effects.append([name,a,b,key,*interval(levels[a][:,j]-levels[b][:,j])])
        with np.load(root/f'e1310/{name}.npz') as z:
            x=z['states'][3]; sug=z['choices'][3]; scores=z['scores'][3,...,1]
        with np.load(root/f'e1308/{name}.npz') as z:
            high=np.concatenate([x[None],z['shadow']])[...,2:].max(-1)>2
        level=current(x,state[:,0])[...,2:].max(-1)
        gain=scores[...,0]-np.take_along_axis(scores,sug[...,None],axis=-1)[...,0]
        take=(sug!=0)&(gain>.01)
        top=np.zeros_like(take)
        for d,m in np.ndindex(len(days),5):
            for code in range(1,5):
                ix=np.flatnonzero(sug[d,m]==code)
                k=take[d,m,ix].sum()
                rank=np.argsort(-level[d,m,ix],kind='stable')
                top[d,m,ix[rank[:k]]]=True
                assert k==top[d,m,ix].sum()
        new=np.choose(sug,high)
        prevent=high[0]&~new
        induce=~high[0]&new
        diff=[]
        for d,date in enumerate(days):
            totals=[(sel[d]&ev[d]).sum() for sel in (take,top) for ev in (prevent,induce)]
            shadow.append([name,date,take[d].sum(),top[d].sum(),(take[d]&top[d]).sum(),*totals])
            diff.append(totals[0]-totals[1]-totals[2]+totals[3])
        effects.append([name,'T','rank','net_events_per_day_member',*interval(np.array(diff)/5)])
    for filename,rows,names in [('daily',daily,'model arm day nh4 max_do air'),('effects',effects,'model arm base metric delta lo hi'),
                                ('shadow',shadow,'model day gain_n rank_n both gain_prevent gain_induce rank_prevent rank_induce'),
                                ('calibration',folds,'block code proposals accepted cutoff')]:
        pd.DataFrame(rows,columns=names.split()).to_csv(out/f'{filename}.csv',mode='x',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=[*models,'report'])
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.mode=='report':report()
    else:simulate(args.mode,args.smoke)
