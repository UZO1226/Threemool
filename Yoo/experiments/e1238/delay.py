"""Closed-loop FCSRL with a bounded fresh, held, or extrapolated NH4 measurement."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1207'))
from replay import old, allowed_days

OUT = Path(os.getenv('E1238_OUT', old.root / 'e1238'))
ARMS = ['fresh', 'hold', 'trend']


def sensor_inputs(current, past):
    now, _, _ = np.split(current, 3)
    _, held, prev = np.split(past[-1], 3)
    earlier = np.split(past[-2], 3)[2]
    return np.concatenate([now, held, np.clip(2*prev-earlier, 0, 10)])


@torch.no_grad()
def run(world):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days = allowed_days()
    episodes = list(product(days, range(5)))
    _, records = old.load_development(None)
    env = old.HistoryEnv({d:records[d] for d in days}, old.fast.FastDynamics(old.WORLDS[world]/'surrogate.pkl'))
    for seed in range(8):
        agent = old.load('full',seed)
        obs = env.reset(episodes*3)
        past = [obs[:,0].clip(0,10).copy() for _ in range(4)]
        values = np.empty((3, len(episodes), env.T, 5))
        for t in range(env.T):
            current = obs[:,0].clip(0,10)
            estimate = sensor_inputs(current, past)
            obs[:,0] = estimate
            obs[:,11] = estimate-past[-1]
            obs[:,12] = estimate-past[0]
            actions = agent.act_det(obs)[:,0].astype(float)
            past = [*past[1:], current]
            obs, _, _, done, info = env.step(actions)
            values[:,:,t] = np.column_stack([info['air'], env.state[:,0], env.state[:,2:].max(1),
                                             current, estimate]).reshape(3,len(episodes),5)
        assert done and np.isfinite(values).all()
        dest = OUT / f'{world}_{seed}.npz'
        temp = dest.with_suffix('.partial.npz')
        np.savez_compressed(temp, values=values, arms=ARMS, day=[d for d,m in episodes],
                            member=[m for d,m in episodes], seed=seed, world=world)
        temp.replace(dest)
        print(world,seed,flush=True)


def summarize():
    rows = []
    for world,seed in product(old.WORLDS,range(8)):
        with np.load(OUT/f'{world}_{seed}.npz') as z:
            values=z['values']
        for period,section in [('all',slice(None)),('early',slice(80)),('late',slice(80,None))]:
            a,n,d,current,estimate = np.moveaxis(values[:,section],-1,0)
            air = a.sum(2).mean(1)/4
            nh = (n>4).sum(2).mean(1)*15
            do = (d>2).sum(2).mean(1)*15
            mae = np.abs(current-estimate).mean((1,2))
            gain = 100*(air[2]/air[1]-1)
            rows.append([world,seed,period,*air,*nh,*do,*mae,gain,nh[2]-nh[1],do[2]-do[1],
                         air[2]<=.99*air[1] and nh[2]<=nh[1] and do[2]<=do[1]])
    cols = ['world','seed','period'] + [f'{k}_{arm}' for k in ('air','nh','do','sensor_mae') for arm in ARMS]
    frame = pd.DataFrame(rows,columns=cols+'air_pct nh_delta do_delta passed'.split())
    frame.to_csv(HERE/'scores.csv', index=False)
    print(frame.query("period=='all'").iloc[:,[0,1,-4,-3,-2,-1]].round(3).to_string(index=False))


if __name__ == '__main__':
    np.testing.assert_array_equal(sensor_inputs(np.array([1.,2.,3.]),[np.array([2.,1.,4.]),np.array([5.,6.,8.])]),[1.,6.,10.])
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run,old.WORLDS))
    summarize()
