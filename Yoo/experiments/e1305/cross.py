"""Replay frozen spatial commands across both response models on matched days."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e1287'))
from replay import Dynamics, models, root

OUT = Path(os.getenv('E1305_OUT', root / 'e1305'))
NAMES = ('legacy', 'mapped')
RULES = ('B', 'D')
METRICS = ('nh4', 'max_do')


def run(evaluator, smoke):
    take = slice(0, 1) if smoke else slice(None)
    with np.load(root/'e1287/inputs.npz') as z:
        days, blocks, state, exo, zone = [z[k][take] for k in ('days','blocks','state','exo','zone')]
    with np.load(root/f'e1287/{evaluator}.npz') as z:
        np.testing.assert_array_equal(z['days'][take], days)
        reference = z['factual'][take]
    schedules, choices = [], []
    for source in NAMES:
        with np.load(root/f'e1304/{source}.npz') as z:
            np.testing.assert_array_equal(z['days'][take], days)
            np.testing.assert_array_equal(z['blocks'][take], blocks)
            assert list(z['arms']) == ['B','N','D']
            schedules.append(z['flows'][[0,2], take])
            choices.append(z['directions'][[0,2], take])
            if source == evaluator:
                original = z['states'][[0,2], take]
    schedules = np.stack(schedules)
    choices = np.stack(choices)
    expected = .982*zone[:,:95].sum(-1)
    np.testing.assert_allclose(schedules.sum(-1), np.broadcast_to(expected[None,None,:,None,:], schedules.shape[:-1]), atol=1e-9, rtol=0)
    shape = (2,2,len(days),5)
    source, rule, day, member = np.indices(shape).reshape(4,-1)
    current, previous = state[day,0], zone[day,0]
    dyn = Dynamics(models[evaluator])
    paths = np.empty((*shape,95,5))
    for t in range(95):
        air = schedules[source,rule,day,member,t]
        pred = dyn.step(current,exo[day,t],air,previous,member)
        current = np.maximum(0,state[day,t+1]+(pred-reference[day,member,t]))
        paths[...,t,:] = current.reshape(*shape,5)
        previous = air
    np.testing.assert_allclose(paths[NAMES.index(evaluator)],original,rtol=0,atol=1e-10)
    assert np.isfinite(paths).all()
    if not smoke:
        with (OUT/f'{evaluator}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,sources=NAMES,rules=RULES,states=paths)
    print(evaluator, paths.shape, 'diagonal and volume verified')


def minutes(states):
    counts = np.stack([(states[...,0]>4).sum(-1),(states[...,2:].max(-1)>2).sum(-1)],axis=-1)
    return 15*counts.mean(axis=-2)


def report():
    daily, effects, factors = [], [], []
    relative = []
    with np.load(root/'e1287/inputs.npz') as z:
        days, blocks = z['days'], z['blocks']
    rng = np.random.default_rng(0)
    draws = np.column_stack([rng.choice(idx,(3000,len(idx))) for idx in
                             (np.flatnonzero(blocks==b) for b in np.unique(blocks))])

    def summary(target, key, diff):
        bounds = np.percentile(diff[draws].mean(axis=1),[2.5,97.5],axis=0)
        for j,k in enumerate(METRICS):
            target.append((*key,k,diff[:,j].mean(),*bounds[:,j]))

    for name in NAMES:
        with np.load(OUT/f'{name}.npz') as z:
            values = minutes(z['states'])
        with np.load(root/f'e1302/{name}.npz') as z:
            bases = minutes(z['states'][:2])
            volumes = .25*z['flows'][:2].sum((2,3))
        for i,source in enumerate(NAMES):
            with np.load(root/f'e1304/{source}.npz') as z:
                flow = z['flows'][[0,2]]
                totals = .25*flow.sum((3,4)).mean(2)
            for a,rule in enumerate(RULES):
                for d,date in enumerate(days):
                    daily.append((name,source,rule,date,totals[a,d],*values[i,a,d],volumes[0,d],*bases[0,d],*bases[1,d]))
                for k,base in enumerate(('L','U')):
                    summary(effects,(name,source,rule,base),values[i,a]-bases[k])
        relative.append(values-bases[1])
    legacy, mapped = relative
    for a,rule in enumerate(RULES):
        for i,source in enumerate(NAMES):
            summary(factors,(rule,'evaluation',source),mapped[i,a]-legacy[i,a])
        for name,q in zip(NAMES,relative):
            summary(factors,(rule,'source',name),q[1,a]-q[0,a])
        summary(factors,(rule,'interaction','both'),(mapped[1,a]-legacy[1,a])-(mapped[0,a]-legacy[0,a]))
    for file,rows,cols in [
        ('daily',daily,'evaluation source rule day volume nh4 max_do recorded_volume recorded_nh4 recorded_max_do uniform_nh4 uniform_max_do'),
        ('effects',effects,'evaluation source rule base metric delta lo hi'),
        ('factors',factors,'rule factor fixed metric delta lo hi'),
    ]:
        tab = pd.DataFrame(rows,columns=cols.split())
        tab.to_csv(OUT/f'{file}.csv',index=False,mode='x')
        if file!='daily': print(tab.to_string(index=False))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('command',choices=[*NAMES,'report'])
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    if args.command=='report': report()
    else: run(args.command,args.smoke)
