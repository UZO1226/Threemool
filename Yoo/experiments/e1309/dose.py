"""Probe equal single-zone cuts at archived feedback states."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e1287'))
from replay import Dynamics, models, root

out=Path(os.getenv('E1309_OUT',root/'e1309'))
names=['U','B','C1','C2','C3']


def schedules(raw):
    front=raw[...,:2].sum(-1)
    dose=.018*np.minimum(front,raw[...,2:].min(-1))
    fraction=np.divide(dose,front,out=np.zeros_like(dose),where=front>0)
    uniform=.982*raw
    comp=uniform.copy()
    comp[...,:2]+=raw[...,:2]*fraction[...,None]
    flows=np.stack([uniform,comp,comp,comp,comp])
    for j in (2,3,4):
        flows[j,...,j]-=dose
        np.testing.assert_allclose(flows[j].sum(-1),uniform.sum(-1),atol=1e-9,rtol=0)
    assert (flows>=.964*raw-1e-9).all() and (flows<=raw+1e-9).all()
    return flows,dose


def simulate(name,smoke):
    sl=slice(0,1) if smoke else slice(None)
    with np.load(root/'e1287/inputs.npz') as z:
        days,blocks,state,exo,raw=[z[k][sl] for k in ['days','blocks','state','exo','zone']]
    with np.load(root/f'e1287/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][sl],days)
        factual=z['factual'][sl]
    with np.load(root/f'e1302/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][sl],days)
        h,r=z['flows'][2:4,sl]
    with np.load(root/f'e1307/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][sl],days)
        x=z['states'][0,sl]
        use_r=z['use_r'][0,sl]
    flows,dose=schedules(raw[:,:95])
    dyn=Dynamics(models[name])
    output=np.empty((5,*x.shape))
    eligible=np.zeros(x.shape[:-1],bool)
    arm,member,t=np.indices((6,5,95)).reshape(3,-1)
    for d in range(len(days)):
        initial=np.broadcast_to(state[d,0],(5,1,5))
        cur=np.concatenate((initial,x[d,:,:-1]),axis=1)
        eligible[d]=(cur[...,0]<=4)&(cur[...,2:].max(-1)<=2)
        command=np.where(use_r[d,...,None],r[d],h[d])
        last=np.concatenate((np.broadcast_to(raw[d,0],(5,1,5)),command[:,:-1]),axis=1)
        air=flows[np.minimum(arm,4),d,t]
        control=arm==5
        air[control]=command[member[control],t[control]]
        pred=dyn.step(cur[member,t],exo[d,t],air,last[member,t],member)
        nxt=np.maximum(0,state[d,t+1]+(pred-factual[d,member,t])).reshape(6,5,95,5)
        np.testing.assert_array_equal(nxt[5],x[d])
        output[:,d]=nxt[:5]
    assert np.isfinite(output).all()
    if name=='mapped':
        for j in (2,3,4):
            assert (output[j,...,j]<=output[1,...,j]+1e-12).all()
    if not smoke:
        with (out/f'{name}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,arms=names,states=output,
                                dose=dose,eligible=eligible,flows=flows)
    print(name,len(days),'days, X reproduced, finite five-way responses and flow identities verified')


def report():
    daily=[]; contrasts=[]; events=[]
    for name in models:
        with np.load(out/f'{name}.npz') as z:
            days,blocks,q,dose,eligible=[z[k] for k in ['days','blocks','states','dose','eligible']]
        pos=dose[:,None,:]>0
        mask=eligible&pos
        n=mask.sum((1,2))
        print(name,'eligible',eligible.sum(),'zero dose', (eligible&~pos).sum(),
              'dates used',np.count_nonzero(n),'of',len(days))
        by_sensor={}
        for j in (2,3,4):
            direct=q[j,...,j]-q[1,...,j]
            same_air=q[j,...,j]-q[0,...,j]
            fields=[direct,abs(direct),100*(direct==0),100*(direct>0),same_air]
            means=np.stack([np.divide(np.where(mask,v,0).sum((1,2)),n,
                            out=np.full(len(days),np.nan),where=n>0) for v in fields],axis=-1)
            by_sensor[j]=means
            for d,date in enumerate(days):
                daily.append([name,j-1,date,n[d],*means[d]])
            for label,ref,changed in [('do',q[0,...,2:].max(-1)>2,q[j,...,2:].max(-1)>2),
                                      ('nh4',q[0,...,0]>4,q[j,...,0]>4)]:
                for d,date in enumerate(days):
                    m=mask[d]
                    events.append([name,j-1,date,label,n[d],(m&ref[d]).sum(),
                                  (m&ref[d]&~changed[d]).sum(),(m&~ref[d]&changed[d]).sum()])
        rng=np.random.default_rng(0)
        draw=np.column_stack([rng.choice(g,(3000,len(g))) for k in np.unique(blocks[n>0])
                              for g in [np.flatnonzero((blocks==k)&(n>0))]])
        for idx,label in [(1,'abs_mg_l'),(2,'flat_pct')]:
            diff=by_sensor[4][:,idx]-by_sensor[3][:,idx]
            lo,hi=np.percentile(diff[draw].mean(1),[2.5,97.5])
            contrasts.append([name,label,np.nanmean(diff),lo,hi])
    for file,rows,cols in [('daily',daily,'model sensor day eligible signed abs flat_pct up_pct net_vs_u'),
                           ('effects',contrasts,'model metric do3_minus_do2 lo hi'),
                           ('events',events,'model sensor day metric eligible crossings prevented induced')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(out/f'{file}.csv',index=False,mode='x')


if __name__=='__main__':
    raw=np.array([[0.,0.,1.,1.,1.],[4.,3.,0.,2.,1.],[1.,1.,4.,5.,3.]])
    flows,dose=schedules(raw)
    np.testing.assert_array_equal(dose,[0,0,.036])
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=[*models,'report'])
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.command=='report':report()
    else:simulate(args.command,args.smoke)
