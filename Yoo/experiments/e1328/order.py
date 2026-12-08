"""Cross-evaluate all permutations of four recorded total airflow commands."""
import argparse
from itertools import permutations
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
ORDERS = np.array(list(permutations(range(4))))
MODES = ('full', 'local', 'cyclic')
METRICS = ('nh4', 'do')


def allocate(recorded):
    total = recorded.sum(-1)
    reordered = total[:, ORDERS]
    factor = reordered / total[:, None, :]
    return recorded[:, None] * factor[..., None]


def simulate(initial, previous, env, air, models, mode, upper):
    current = initial.copy()
    outputs = []
    zones = (2,3,4) if mode == 'local' else (3,4,2)
    for h in range(4):
        x = np.column_stack((current, env[:,h], air[:,h]/1000, previous/1000))
        changes = []
        for j, model in enumerate(models):
            cols = x
            if j >= 2 and mode != 'full':
                z = zones[j-2]
                cols = x[:, [*range(14),14+z,19+z]]
            changes.append(model.predict(cols))
        current = np.clip(current + np.column_stack(changes), 0, upper)
        outputs.append(current)
        previous = air[:,h]
    return np.stack(outputs, axis=1)


def choose(costs, selectors):
    seen = costs[:,:,selectors,:]
    eligible = (seen <= seen[:,:1]).all(axis=(2,3))
    return np.where(eligible, seen.sum(axis=(2,3)), np.inf).argmin(axis=1)


def smoke():
    air = allocate(np.array([[[1.,2.],[2.,1.],[3.,3.],[2.,2.]]]))
    np.testing.assert_allclose(air.sum(axis=(2,3)),16)
    np.testing.assert_array_equal(air[:,0],air[:,6])
    c = np.full((1,24,3,2),2)
    c[:,5,0,0] = 1
    c[:,5,1,1] = 0
    c[:,5,2] = 4
    assert choose(c,[0,1]).item() == 5 and choose(c,[0,1,2]).item() == 0
    c[:,:,2] = 0
    assert choose(c,[0,1]).item() == 5


def run(out):
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    raw = np.load(ROOT/'e1287/inputs.npz')
    chronological = np.argsort(raw['days'])
    days,state,exo,zone = [raw[k][chronological] for k in ('days','state','exo','zone')]
    rows = []
    for f in range(3):
        parent = np.load(ROOT/f'e1326/fold{f}.npz')
        base,upper = joblib.load(ROOT/f'e1322/models{f}.joblib')
        restricted = joblib.load(ROOT/f'e1326/models{f}.joblib')
        start = 18+9*f
        np.testing.assert_array_equal(days[start:start+9],parent['test'])
        day = np.repeat(np.arange(start,start+9),23)
        t = np.tile(np.arange(3,92,4),9)
        k = t[:,None]+np.arange(4)
        recorded = zone[day[:,None],k]
        total = recorded.sum(-1)
        ok = ((total>0)&(total<=9000)).all(1)
        day,t,k,recorded = day[ok],t[ok],k[ok],recorded[ok]
        air = allocate(recorded)
        np.testing.assert_allclose(air.sum((2,3)),np.broadcast_to(recorded.sum((1,2))[:,None],air.shape[:2]),rtol=1e-13)
        outcomes = []
        for m, mode in enumerate(MODES):
            models = base[1] if m==0 else base[1][:2]+restricted[mode]
            path = simulate(np.repeat(state[day,t],24,axis=0), np.repeat(zone[day,t-1],24,axis=0),
                            np.repeat(exo[day[:,None],k],24,axis=0), air.reshape(-1,4,5),
                            models,mode,upper).reshape(-1,24,4,5)
            np.testing.assert_array_equal(path[:,0],parent['paths'][m,0,day-start,t-3])
            outcomes.append(np.stack(((path[...,0]>4).sum(2),(path[...,2:].max(-1)>2).sum(2)),axis=-1))
        costs = np.stack(outcomes,axis=2).astype(np.int8)
        all_models = list(range(3))
        joint = choose(costs, all_models)
        held = np.stack([choose(costs,[a for a in all_models if a!=m]) for m in all_models],axis=1)
        np.savez_compressed(out/f'fold{f}.npz',days=days[day],t=t,orders=ORDERS,costs=costs,held=held,joint=joint)
        any_strict = (costs<costs[:,:1]).all((2,3)).any(1)
        for m, mode in enumerate(MODES):
            for scenario, pick in [('held',held[:,m]),('joint',joint)]:
                delta = costs[np.arange(len(t)),pick,m]-costs[:,0,m]
                possible = costs[:,:,m].min(1)<costs[:,0,m]
                for d in range(start,start+9):
                    mask = day==d
                    for j, metric in enumerate(METRICS):
                        v = delta[mask,j]
                        rows.append((days[d],f,mode,scenario,metric,mask.sum(),sum(pick[mask]!=0),
                                     sum(v<0),sum(v>0),sum(possible[mask,j]),sum(any_strict[mask]),
                                     15*v.mean() if len(v) else np.nan))
    daily = pd.DataFrame(rows,columns='day fold mode scenario metric windows changed better worse possible all_strict minutes'.split())
    daily.to_csv(out/'daily.csv',index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    draws = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    summaries = []
    for group, table in daily.groupby(['mode','scenario','metric']):
        v = table.sort_values('day').minutes.to_numpy()
        summaries.append((*group,*table[['windows','changed','better','worse','possible','all_strict']].sum(),
                          v.mean(),*np.quantile(v[draws].mean(1),[.025,.975])))
    summary = pd.DataFrame(summaries,columns='mode scenario metric windows changed better worse possible all_strict mean lo hi'.split())
    summary.to_csv(out/'summary.csv',index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    if parser.parse_args().smoke:
        smoke()
    else:
        run(Path(os.getenv('E1328_OUT',ROOT/'e1328')))
