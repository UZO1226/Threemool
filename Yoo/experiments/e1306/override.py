"""Test an oxygen override on a persistent spatial allocation."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e1287'))
from replay import Dynamics, models, root

OUT = Path(os.getenv('E1306_OUT', root / 'e1306'))
RULES = ('X', 'A', 'H', 'D')
# Column 0 is the default. Column 1 is used when only DO exceeds its limit.
DIRECTIONS = np.array([[1,-1],[1,0],[1,1],[0,-1]], dtype=np.int8)
ARMS = ('L','U',*RULES)
PAIRS = [('X','L'),('X','U'),('X','H'),('X','A'),('X','D'),('A','H'),('A','U')]


def select(rule, current):
    only_do = (current[...,0] <= 4) & (current[...,2:].max(-1) > 2)
    return DIRECTIONS[rule, only_do.astype(int)]


def simulate(name, smoke):
    take = slice(0,1) if smoke else slice(None)
    with np.load(root/'e1287/inputs.npz') as z:
        days, blocks, state, exo, zone = [z[k][take] for k in ('days','blocks','state','exo','zone')]
    with np.load(root/f'e1287/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][take], days)
        factual = z['factual'][take]
    with np.load(root/f'e1302/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][take],days)
        np.testing.assert_array_equal(z['blocks'][take],blocks)
        candidates = z['flows'][[3,1,2],take]
        fixed = z['states'][2,take]
    with np.load(root/f'e1304/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][take],days)
        assert z['arms'][2]=='D'
        prior_d = z['states'][2,take]
    dyn = Dynamics(models[name])
    shape = (len(RULES),len(days),5)
    rule,day,member = np.indices(shape).reshape(3,-1)
    cur, prev = state[day,0], zone[day,0]
    q = np.empty((*shape,95,5))
    applied = np.empty_like(q)
    dirs = np.empty((*shape,95),dtype=np.int8)
    for t in range(95):
        choice = select(rule,cur)
        air = candidates[choice+1,day,t]
        np.testing.assert_allclose(air.sum(1), .982*zone[day,t].sum(1), atol=1e-9, rtol=0)
        pred = dyn.step(cur,exo[day,t],air,prev,member)
        cur = np.maximum(0,state[day,t+1]+(pred-factual[day,member,t]))
        q[...,t,:] = cur.reshape(*shape,5)
        applied[...,t,:] = air.reshape(*shape,5)
        dirs[...,t] = choice.reshape(shape)
        prev = air
    np.testing.assert_array_equal(q[2],fixed)
    np.testing.assert_array_equal(q[3],prior_d)
    assert np.isfinite(q).all()
    if not smoke:
        with (OUT/f'{name}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,rules=RULES,states=q,flows=applied,directions=dirs)
    print(name, q.shape,'fixed H, previous D and total air verified')


def report():
    daily, contrasts = [], []
    for name in models:
        with np.load(OUT/f'{name}.npz') as z:
            days,blocks,q,flow,dirs = [z[k] for k in ('days','blocks','states','flows','directions')]
        with np.load(root/f'e1302/{name}.npz') as z:
            states = np.concatenate([z['states'][:2],q])
            ref_vol = z['flows'][:2].sum((2,3))*.25
        volumes = np.concatenate([ref_vol,flow.sum((3,4)).mean(2)*.25])
        mins = 15*np.stack([(states[...,0]>4).sum(3).mean(2),(states[...,2:].max(-1)>2).sum(3).mean(2)],-1)
        rng = np.random.default_rng(0)
        draws = np.column_stack([rng.choice(g,(3000,len(g))) for g in [np.flatnonzero(blocks==k) for k in sorted(set(blocks))]])
        for a,label in enumerate(ARMS):
            for d,date in enumerate(days):
                # L and U have no spatial diversion relative to their own base.
                command = dirs[a-2,d] if a>=2 else np.zeros((5,95),int)
                daily.append([name,label,date,volumes[a,d],*mins[a,d],100*(command==1).mean(),100*(command==-1).mean()])
        for arm,base in PAIRS:
            delta = mins[ARMS.index(arm)]-mins[ARMS.index(base)]
            interval = np.percentile(delta[draws].mean(1),[2.5,97.5],axis=0)
            for j,k in enumerate(('nh4','max_do')):
                contrasts.append([name,arm,base,k,delta[:,j].mean(),*interval[:,j]])
    pd.DataFrame(daily,columns='model arm day volume nh4 max_do h_pct r_pct'.split()).to_csv(OUT/'daily.csv',index=False,mode='x')
    tab = pd.DataFrame(contrasts,columns='model arm base metric delta lo hi'.split())
    tab.to_csv(OUT/'effects.csv',index=False,mode='x')
    print(tab.to_string(index=False))


if __name__=='__main__':
    test=np.zeros((4,5))
    test[:,0]=[4,5,4,5]
    test[:,3]=[2,2,3,3]
    for i,row in enumerate([[1,1,-1,1],[1,1,0,1],[1,1,1,1],[0,0,-1,0]]):
        np.testing.assert_array_equal(select(i,test), row)
    cli=argparse.ArgumentParser()
    cli.add_argument('command',choices=[*models,'report'])
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    if args.command=='report': report()
    else: simulate(args.command,args.smoke)
