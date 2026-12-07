"""Test two acceptance rules on the unchanged e1314 P4 proposal."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from candidates import menu
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'e1287'))
from replay import Dynamics, models, root

out = Path(os.getenv('E1316_OUT', root/'e1316'))
arms = ('V2','G2')


def violations(state):
    return np.stack([state[...,0]>4, state[...,2:].max(-1)>2],axis=-1)


def predict(planner, state, exo, old, air, uniform, held, steps):
    size, candidates = air.shape[:2]
    row, action, slot = np.indices((size,candidates,4)).reshape(3,-1)
    member = slot + (slot >= held[row])
    q, previous, flow = state[row], old[row], air[row,action]
    cost = np.zeros((len(row),2),np.int8)
    for _ in range(steps):
        q = planner.step(q,exo[row],flow,previous,member)
        cost += violations(q)
        previous, flow = flow, uniform[row]
    return cost.reshape(size,candidates,4,2)


def propose(planner, q, exo, old, book, held, steps):
    base = predict(planner,q,exo,old,book[:,:1],book[:,0],held,steps)[:,0]
    active = np.flatnonzero(base.any(axis=(1,2)))
    proposal = np.zeros(len(q),np.int8)
    cost = np.full((len(q),6,4,2),-1,np.int8)
    cost[:,0] = base
    if len(active):
        i = active
        cost[i,1:] = predict(planner,q[i],exo[i],old[i],book[i,1:],book[i,0],held[i],steps)
        summed = cost[i].sum(2)
        valid = (summed<=summed[:,:1]).all(-1)
        proposal[i] = np.where(valid,summed.sum(-1),100).argmin(1)
    improvement = base - cost[np.arange(len(q)),proposal]
    votes = ((improvement.min(-1)>=0)&(improvement.max(-1)>0)).sum(-1)
    gain = improvement.sum(axis=(1,2))
    return proposal,votes,gain,cost


def simulate(name,smoke):
    sl = slice(1) if smoke else slice(None)
    with np.load(root/'e1287/inputs.npz') as z:
        days,blocks,logged,exo,zone = [z[k][sl] for k in ('days','blocks','state','exo','zone')]
    with np.load(root/f'e1302/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][sl],days)
        raw = zone[:,:95]
        flow = np.stack([.982*raw,*menu(raw,*z['flows'][2:4,sl])])
    with np.load(root/f'e1287/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][sl],days)
        factual = z['factual'][sl]
    planner, evaluator = Dynamics(models['mapped']), Dynamics(models[name])
    arm,d,m = np.indices((2,len(days),5)).reshape(3,-1)
    cur,old = logged[d,0],zone[d,0]
    shape = (len(d),95)
    path = np.empty((*shape,5))
    cost = np.empty((*shape,6,4,2),np.int8)
    choices = np.empty(shape,np.int8)
    proposals = np.empty_like(choices)
    for t in range(95):
        book = flow[:,d,t].transpose(1,0,2)
        prop,votes,gain,cost[:,t] = propose(planner,cur,exo[d,t],old,book,m,min(4,95-t))
        choices[:,t] = np.where(np.where(arm==0,votes>=2,gain>=2),prop,0)
        proposals[:,t] = prop
        air = flow[choices[:,t],d,t]
        pred = evaluator.step(cur,exo[d,t],air,old,m)
        cur = np.maximum(0,logged[d,t+1]+(pred-factual[d,m,t]))
        old = air
        path[:,t] = cur
    assert np.isfinite(path).all()
    def unpack(a):
        return a.reshape(2,len(days),5,*a.shape[1:])
    print(name, len(days), 'days. proposed',np.count_nonzero(unpack(proposals),axis=(1,2,3)),
          'accepted',np.count_nonzero(unpack(choices),axis=(1,2,3)),flush=True)
    if not smoke:
        with (out/f'{name}.npz').open('xb') as dest:
            np.savez_compressed(dest,days=days,blocks=blocks,arms=arms,states=unpack(path),choice=unpack(choices),
                                proposal=unpack(proposals),cost=unpack(cost))


def report():
    daily, effects = [], []
    with np.load(root/'e1287/inputs.npz') as z:
        days,blocks,zone = z['days'],z['blocks'],z['zone']
    rng = np.random.default_rng(0)
    strata = [np.flatnonzero(blocks==b) for b in np.unique(blocks)]
    draw = np.column_stack([rng.choice(g,(3000,len(g))) for g in strata])
    for name in models:
        with np.load(out/f'{name}.npz') as z:
            paths = dict(zip(arms,z['states']))
        with np.load(root/f'e1314/{name}.npz') as z:
            paths['P4'] = z['states'][0]
        with np.load(root/f'e1302/{name}.npz') as z:
            paths['L'],paths['U'] = z['states'][:2]
        minutes = {}
        for label,path in paths.items():
            minutes[label] = 3*violations(path).sum(axis=(1,2))
            for i,day in enumerate(days):
                daily.append([name,label,day,*minutes[label][i],zone[i,:95].sum()*.25*(1 if label=='L' else .982)])
        for label,ref in [('V2','G2'),*[(a,b) for a in arms for b in ('L','U','P4')]]:
            delta = minutes[label]-minutes[ref]
            ci = np.percentile(delta[draw].mean(1),[2.5,97.5],axis=0)
            for k,metric in enumerate(('nh4','max_do')):
                effects.append([name,label,ref,metric,delta[:,k].mean(),*ci[:,k]])
    for file,rows,cols in [('daily',daily,'model arm day nh4 max_do air'),('effects',effects,'model arm base metric delta lo hi')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(out/f'{file}.csv',mode='x',index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=[*models,'report'])
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    if args.mode=='report':
        report()
    else:
        simulate(args.mode,args.smoke)
