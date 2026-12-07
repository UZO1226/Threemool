"""Replay spatial aeration with advance DO warnings and a one-step alternative."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e1287'))
from replay import Dynamics, models, root

out = Path(os.getenv('E1307_OUT', root / 'e1307'))
arms = ['X', 'T', 'M']


def warnings(current, previous):
    oxygen = current[..., 2:]
    maximum = oxygen.max(-1)
    gate = current[..., 0] <= 4
    reactive = maximum > 2
    trend = (2 * oxygen - previous[..., 2:]).max(-1) > 2
    return gate & np.stack([reactive, reactive | trend, maximum > 1.8])


def simulate(name, smoke):
    take = slice(0, 1) if smoke else slice(None)
    with np.load(root/'e1287/inputs.npz') as z:
        days, blocks, state, exo, zone = [z[k][take] for k in ('days','blocks','state','exo','zone')]
    with np.load(root/f'e1287/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][take], days)
        factual = z['factual'][take]
    with np.load(root/f'e1302/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][take], days)
        h, reverse = z['flows'][2:4,take]
    with np.load(root/f'e1306/{name}.npz') as z:
        assert z['rules'][0]=='X'
        np.testing.assert_array_equal(z['days'][take], days)
        archived_x = z['states'][0,take]
    shape = (4,len(days),5)
    rule, day, member = np.indices(shape).reshape(3,-1)
    cur, last, prev_air = state[day,0], state[day,0], zone[day,0]
    dyn = Dynamics(models[name])
    states = np.empty((*shape,95,5))
    chosen = np.empty((*shape,95),bool)
    for t in range(95):
        # The fourth batch copies the X history but always commands R for this step.
        use_r = warnings(cur,last)[np.minimum(rule,2),np.arange(len(rule))]
        use_r[rule==3] = True
        air = np.where(use_r[:,None], reverse[day,t], h[day,t])
        np.testing.assert_allclose(air.sum(-1),.982*zone[day,t].sum(-1),rtol=0,atol=1e-9)
        pred = dyn.step(cur,exo[day,t],air,prev_air,member)
        nxt = np.maximum(0,state[day,t+1]+(pred-factual[day,member,t]))
        states[...,t,:] = nxt.reshape(*shape,5)
        chosen[...,t] = use_r.reshape(shape)
        last,cur,prev_air = cur.copy(),nxt,air
        for values in (cur,prev_air):
            values[rule==3] = values[rule==0]
    np.testing.assert_array_equal(states[0],archived_x)
    assert np.isfinite(states).all()
    if not smoke:
        with (out/f'{name}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,arms=arms,states=states[:3],
                                use_r=chosen[:3],shadow=states[3])
    print(name, len(days), 'days, X matched archive, volumes verified')


def report():
    daily, effects, alerts = [], [], []
    metrics = ['nh4_min','do_min','do_onsets']
    with np.load(root/'e1287/inputs.npz') as z:
        start, zone = z['state'][:,0], z['zone'][:,:95]
    for name in models:
        with np.load(out/f'{name}.npz') as z:
            days, blocks, states, shadow, chosen = [z[k] for k in ('days','blocks','states','shadow','use_r')]
        with np.load(root/f'e1302/{name}.npz') as z:
            states = np.concatenate((states,z['states'][:2]))
        initial = np.broadcast_to(start[None,:,None,None],states[:,:,:,:1].shape)
        prior = np.concatenate((initial,states[:,:,:,:-1]),axis=3)
        do = states[...,2:].max(-1)>2
        was_high = prior[...,2:].max(-1)>2
        values = np.stack([(states[...,0]>4).sum(3)*15,do.sum(3)*15,(do & ~was_high).sum(3)],-1).mean(2)
        labels = arms+['L','U']
        volume = zone.sum((1,2))*.25
        for a,label in enumerate(labels):
            for d,date in enumerate(days):
                daily.append([name,label,date,volume[d]*(1 if label=='L' else .982),*values[a,d]])
        rng = np.random.default_rng(0)
        draw = np.column_stack([rng.choice(g,(3000,len(g))) for g in
                                (np.flatnonzero(blocks==k) for k in np.unique(blocks))])
        for arm,base in [('T','L'),('T','U'),('T','X'),('T','M'),('M','X')]:
            delta = values[labels.index(arm)]-values[labels.index(base)]
            ci = np.percentile(delta[draw].mean(1),[2.5,97.5],axis=0)
            for j,metric in enumerate(metrics):
                effects.append([name,arm,base,metric,delta[:,j].mean(),*ci[:,j]])
        x = prior[0]
        prev = np.concatenate((x[:,:,:1],x[:,:,:-1]),axis=2)
        eligible = (x[...,0]<=4)&~was_high[0]
        shadow_high = shadow[...,2:].max(-1)>2
        for label,alarm in [('all',eligible),('T',warnings(x,prev)[1]),('M',warnings(x,prev)[2])]:
            sel = alarm & eligible
            hit = sel & do[0]
            alerts.append([name,label,eligible.sum(),(eligible&do[0]).sum(),sel.sum(),hit.sum(),
                           (sel&~do[0]).sum(),(hit&~shadow_high).sum(),(sel&~do[0]&shadow_high).sum()])
    for filename,rows,cols in [
        ('daily',daily,['model','arm','day','air_m3',*metrics]),
        ('effects',effects,'model arm base metric delta lo hi'.split()),
        ('alerts',alerts,'model rule eligible crossings alerts hits false_alarms prevented induced'.split())]:
        pd.DataFrame(rows,columns=cols).to_csv(out/f'{filename}.csv',index=False,mode='x')


if __name__=='__main__':
    current=np.array([[4.,0,2.,1.,1.],[4.,0,1.8,1.,1.],[4.1,0,3.,1.,1.]])
    last=current.copy()
    last[0,2]=1.9
    np.testing.assert_array_equal(warnings(current,last),[[0,0,0],[1,0,0],[1,0,0]])
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=[*models,'report'])
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.command=='report': report()
    else: simulate(args.command,args.smoke)
