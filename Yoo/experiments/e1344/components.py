"""Factor the T to Q change into four flow operations and replay each combination."""
import argparse
from itertools import permutations
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'e30'))
from surrogate_dw import features

ROOT = Path('/home/jio/fcsrl_src/results')
FACTORS = ('history','offset','hold','shares')
METRICS = ('volume','terminal_nh4','nh4_minutes','do_minutes')


def contributions(values):
    """values[mask] contains an outcome under one combination of operations."""
    effects = np.zeros((4,*values.shape[1:]))
    for order in permutations(range(4)):
        mask = 0
        for i in order:
            after = mask | (1 << i)
            effects[i] += (values[after]-values[mask])/24
            mask = after
    return effects


def smoke():
    values = np.array([int(bool(i&1)) + 4*int(i&3 == 3) for i in range(16)])
    np.testing.assert_allclose(contributions(values),[3,2,0,0])


def run(out):
    out.mkdir(exist_ok=False)
    with np.load(ROOT/'e1287/inputs.npz') as raw:
        order = raw['days'].argsort()
        days,q,exo = [raw[k][order] for k in ('days','zone','exo')]
    daily = []
    for fold in range(3):
        with np.load(ROOT/f'e1343/fold{fold}.npz') as prev:
            u,dates = prev['u'],prev['dates']
            old_targets = prev['targets'][[1,2]]
            prior = prev['air'][1,:,3]
            endpoint_commands = prev['air'][[1,2],:,4]
            endpoint_paths = prev['second'][[1,2]]
        with np.load(ROOT/f'e1342/fold{fold}.npz') as prev:
            np.testing.assert_equal(prev['dates'],dates)
            np.testing.assert_equal(prev['u'],u)
            initial = prev['paths'][0,3,:,3]
            allow = prev['paths'][0,3,:,2,0] > 4
        d = days.searchsorted(dates)
        v = u+4
        origins = (q[d,v],prior)
        offsets = np.stack((q[d,v-1].sum(1),prior.sum(1)))
        shifts = old_targets-offsets
        banks,upper = joblib.load(ROOT/f'e1322/models{fold}.joblib')
        commands,paths = [],[]
        for mask in range(16):
            hist,offset,hold,shares = [(mask>>i)&1 for i in range(4)]
            proposal = (old_targets[hist] if hist==offset else offsets[offset]+shifts[hist])
            hold_total = origins[hold].sum(1)
            weight = origins[shares]
            total = weight.sum(1,keepdims=True)
            ratio = np.divide(weight,total,out=np.full_like(weight,.2),where=total>0)
            accepted = (proposal < hold_total) | allow
            vol = np.where(accepted,np.maximum(proposal,0),hold_total)
            cmd = ratio*vol[:,None]
            if hold==shares:
                cmd[~accepted] = origins[hold][~accepted]
            if mask in (0,15):
                archived = endpoint_commands[int(mask==15)]
                np.testing.assert_allclose(cmd,archived,atol=1e-8,rtol=0)
                cmd = archived
            commands.append(cmd)
            state,previous = initial,prior
            second = []
            for j in range(4):
                x = features(state,exo[d,v+1+j],cmd,previous)
                state = np.clip(state+np.column_stack([reg.predict(x) for reg in banks[1]]),0,upper)
                second.append(state)
                previous = cmd
            path = np.stack(second,axis=1)
            paths.append(path)
            metrics = np.column_stack((prior.sum(1)+cmd.sum(1),path[:,-1,0],
                                       (path[...,0]>4).sum(1)*15,(path[...,2:]>2).any(-1).sum(1)*15))
            for date in np.unique(dates):
                daily.append((fold,date,mask,*metrics[dates==date].mean(0)))
        paths = np.stack(paths)
        np.testing.assert_equal(paths[[0,15]],endpoint_paths)
        np.savez_compressed(out/f'fold{fold}.npz',dates=dates,u=u,commands=commands,paths=paths)
    frame = pd.DataFrame(daily,columns=['fold','date','mask',*METRICS])
    frame.to_csv(out/'daily.csv',index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    blocks = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    rows = []
    for metric in METRICS:
        values = frame.pivot(index='mask',columns=['fold','date'],values=metric).values
        effects = contributions(values)
        np.testing.assert_allclose(effects.sum(0),values[-1]-values[0],atol=1e-9)
        series = dict(zip(FACTORS,effects))
        series['Q-T'] = values[-1]-values[0]
        if metric in METRICS[:2]:
            for i in (0,1,3):
                series['hold-'+FACTORS[i]] = effects[2]-effects[i]
        for label,delta in series.items():
            rows.append((metric,label,delta.mean(),*np.quantile(delta[blocks].mean(1),[.025,.975])))
    results = pd.DataFrame(rows,columns='metric term mean lo hi'.split())
    results.to_csv(out/'intervals.csv',index=False)
    print(results.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1344')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    smoke() if args.smoke else run(args.out)
