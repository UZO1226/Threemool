"""Separate level and response contributions to exceedances on fixed trajectories."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
BASES = ('N','C','O')
RESPONSES = ('N','C')
TARGETS = ('DO','NH4')


def flags(state):
    return np.stack(((state[...,2:5] > 2).any(axis=-1), state[...,0] > 4), axis=-1)


def change(base, response):
    return flags(base + response).astype(np.int8) - flags(base)


def contributions(grid):
    nn, nc, cn, cc = (grid[key] for key in ('NN','NC','CN','CC'))
    level = ((cn-nn)+(cc-nc))/2
    response = ((nc-nn)+(cc-cn))/2
    return dict(level=level, response=response, level_minus_response=level-response,
                interaction=cc-cn-nc+nn)


def smoke():
    water = np.array([4., 0., 1.875, 1.75, 2.0])
    delta = np.array([0., 0., .25, 0., -.25])
    np.testing.assert_equal(change(water,delta),[1,0])
    water[2] -= .125
    np.testing.assert_equal(change(water,delta),[0,0])
    example = contributions(dict(NN=0, NC=0, CN=-1, CC=-1))
    assert example['level']==-1 and example['response']==0


def evaluate(out):
    raw = np.load(ROOT/'e1287/inputs.npz')
    order = raw['days'].argsort()
    dates, water = raw['days'][order],raw['state'][order]
    out.mkdir(exist_ok=False)
    rows = []
    for f in range(3):
        z = np.load(ROOT/f'e1362/fold{f}.npz')
        days = np.arange(18+f*9,27+f*9)
        np.testing.assert_equal(z['dates'], dates[days])
        np.testing.assert_equal(z['arms'], ['logged','reduced'])
        np.testing.assert_equal(z['methods'][:2], ['none','recent'])
        t = np.arange(8,92)
        np.testing.assert_equal(z['t'],t)
        observed = water[days[:,None,None],t[:,None]+np.arange(1,5)]
        # mode, base, response, day, origin, horizon, target
        flips = np.empty((2,3,2,9,84,4,2),dtype=np.int8)
        paths = z['paths']
        for m,mode in enumerate(z['modes']):
            logged = paths[m,:2,:,0]
            reduced = paths[m,:2,:,1]
            responses = reduced-logged
            base_states = [*logged,observed]
            for i,base in enumerate(base_states):
                for j,resp in enumerate(responses):
                    shifts = change(base,resp)
                    flips[m,i,j] = shifts
                    if i==j:
                        np.testing.assert_equal(shifts,flags(reduced[j]).astype(int)-flags(logged[j]))
            for k,target in enumerate(TARGETS):
                grid = {}
                for i,base in enumerate(BASES):
                    for j,response in enumerate(RESPONSES):
                        name = base+response
                        values = flips[m,i,j,...,k]
                        minutes = values.sum((1,2))*15/84
                        grid[name] = minutes
                        for metric,v in [('minutes',minutes),('cut_only',(values==1).sum((1,2))),
                                         ('log_only',(values==-1).sum((1,2)))]:
                            rows.extend(zip([f]*9,z['dates'],[mode]*9,[target]*9,[name]*9,[metric]*9,v))
                parts = contributions(grid)
                np.testing.assert_allclose(parts['level']+parts['response'],grid['CC']-grid['NN'],atol=1e-12)
                for name,v in parts.items():
                    rows.extend(zip([f]*9,z['dates'],[mode]*9,[target]*9,[name]*9,['minutes']*9,v))
        np.savez_compressed(out/f'fold{f}.npz',dates=z['dates'],t=t,modes=z['modes'],bases=BASES,
                            responses=RESPONSES,targets=TARGETS,flips=flips)
    daily = pd.DataFrame(rows,columns=['fold','date','mode','target','term','metric','value'])
    daily.to_csv(out/'daily.csv',index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    idx = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    records = []
    for keys,group in daily[daily.metric=='minutes'].groupby(['mode','target','term']):
        v = group.sort_values(['fold','date']).value.to_numpy()
        records.append((*keys,v.mean(),*np.quantile(v[idx].mean(1),[.025,.975])))
    table = pd.DataFrame(records,columns=['mode','target','term','mean','lo','hi'])
    table.to_csv(out/'intervals.csv',index=False)
    print(table.to_string(index=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT/'e1363')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    if args.smoke:
        smoke()
    else:
        evaluate(args.out)
