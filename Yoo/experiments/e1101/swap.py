"""Replay matched DARROW dates under a three-factor input exchange."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1096'))
from sweep import ROOT, T, evaluation

OUT = ROOT / 'e1101'
RULES = ['t0.6', 't0.3', '111']


def pair_dates():
    pairs = pd.read_csv(ROOT/'e1100/pairs.csv').query("comparison=='4_to_5'").sort_values('left')
    assert len(pairs) == 22
    right = pairs.right.to_numpy()
    rng = np.random.default_rng(1101)
    return pairs.left.to_numpy(), np.stack([right, rng.permutation(right)])


def archive(split, draw, dates):
    with np.load(ROOT/f'e1096/{split}_{draw}.npz') as z:
        names = list(z['names'])
        by_day = list(z['day'][::5])
        values = z['metrics'][[names.index(x) for x in RULES]].reshape(3,-1,5,4)
        return values[:,[by_day.index(d) for d in dates]].transpose(1,0,2,3)


def replay(draw, smoke):
    OUT.mkdir(exist_ok=True)
    tr, dev, env, floor = T.base.world('raw')
    evaluation.reuse_identical_predictions(env)
    feedback = joblib.load(ROOT/'e225/feedback.joblib')
    left, rights = pair_dates()
    if smoke:
        left, rights = left[:1], rights[:1,:1]
    dest = OUT/f'{draw}.npz'
    if not smoke and dest.exists():
        with np.load(dest) as saved:
            assert saved['metrics'].shape == (2,22,9,3,5,4)
        return
    left_noise = T.p.timing.block_noise(draw,len(tr))[[tr.index(d) for d in left]]
    n = len(left)
    metrics = np.empty((len(rights),n,9,3,5,4))
    jumps = np.empty((len(rights),n,9,5,2))
    inputs = []
    for perm,right in enumerate(rights):
        right_noise = T.p.timing.block_noise(draw,len(dev))[[dev.index(d) for d in right]]
        for cell in range(9):
            mask = min(cell,7)
            episodes=[]
            for i,(l,r) in enumerate(zip(left,right)):
                row = env.day_data[r if mask&1 else l].copy()
                row['exo'] = env.day_data[r if mask&2 else l]['exo']
                row['frac'] = env.day_data[r if mask&4 else l]['frac']
                np.testing.assert_allclose(env.day_data[l]['exo'][:,2:4],env.day_data[r]['exo'][:,2:4],rtol=0,atol=1e-8)
                key = f'swap{i}'
                env.day_data[key] = row
                episodes.extend([(key,m) for _ in RULES for m in range(5)])
            env.reset(episodes)
            noise = np.repeat(right_noise if cell==8 else left_noise,15,axis=0)
            rule = np.tile(np.repeat(np.arange(3),5),n)
            start = env.state.copy()
            peak = np.zeros((len(rule),2))
            steps, sampled = [], []
            for t in range(95):
                if t<84 and t%12==0:
                    act = np.where(rule==2,1,np.where((t==0)|(env.state[:,0]<=np.where(rule==0,.6,.3)),0,2))
                scale = T.p.LEVELS[act,int(t%12>=6)] + noise[:,t//12] if t<84 else 1.
                collect = draw==24401 and t%12==0
                if collect:
                    before, prev = env.state[rule==2].copy(), env.prev_zone[rule==2].copy()
                steps.append(T.p.advance(env,feedback,scale,floor)[1])
                if collect:
                    sampled.append(np.c_[before,env.x['exo'][rule==2,t],env.prev_zone[rule==2]/1000,prev/1000])
                if t<12:
                    delta = np.abs(env.state-start)
                    peak = np.maximum(peak,np.c_[delta[:,0],delta[:,2:].max(1)])
            metrics[perm,:,cell] = T.base.metrics(np.stack(steps,axis=1)).reshape(n,3,5,4)
            jumps[perm,:,cell] = peak[rule==2].reshape(n,5,2)
            if sampled:
                inputs.append(np.stack(sampled,axis=1).reshape(n,5,8,24))
        for cell,split,dates in [(0,'held',left),(8,'dev_raw',right)]:
            np.testing.assert_allclose(metrics[perm,:,cell],archive(split,draw,dates),atol=1e-7,rtol=0)
    if not smoke:
        kwargs = dict(metrics=metrics,jumps=jumps,left=left.astype(str),rights=rights.astype(str),draw=draw)
        if inputs:
            kwargs['inputs'] = np.stack(inputs).reshape(len(rights),9,n,5,8,24).swapaxes(1,2)
        temp = dest.with_suffix('.part.npz')
        np.savez_compressed(temp,**kwargs)
        temp.replace(dest)
    print('Original endpoint metrics reproduced',draw,'smoke' if smoke else 'full',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('draw',type=int,choices=range(24401,24409))
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    replay(args.draw,args.smoke)
