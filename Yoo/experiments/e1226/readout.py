"""Trace a measured NH4 update through the direct and encoded actor inputs."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1207'))
from replay import allowed_days, old

OUT = Path(os.getenv('E1226_OUT', old.root/'e1226'))
TABLES = Path(os.getenv('E1226_TABLES', HERE))
TIMES = np.arange(4, 93)
ARMS = ('full', 'frozen')


def observations():
    with np.load(old.root/'e1212/v11_observations.npz') as source:
        days = source['days']
        data = source['real'].reshape(33,5,95,13)
    np.testing.assert_array_equal(days, allowed_days())
    for member in range(1,5):
        np.testing.assert_array_equal(data[:,0],data[:,member])
    obs = data[:,0]
    actual = obs[:,TIMES,:]
    previous = obs[:,TIMES-1,0]
    four_ago = obs[:,TIMES-4,0]
    np.testing.assert_array_equal(actual[:,:,11],actual[:,:,0]-previous)
    np.testing.assert_array_equal(actual[:,:,12],actual[:,:,0]-four_ago)
    held = actual.copy()
    held[:,:,0] = previous
    held[:,:,11] = 0
    held[:,:,12] = previous-four_ago
    return days, held.reshape(-1,13), actual.reshape(-1,13)


def air(action):
    return (4500*(1+action.ravel().astype(float))).reshape(33,len(TIMES))


@torch.no_grad()
def route_commands(agent, held, actual):
    inputs = [agent._t(agent.obs_normalizer(x)) for x in (held,actual)]
    features = [agent.fixed_encoder.zs(x) for x in inputs]
    commands = np.empty((2,2,33,len(TIMES)))
    for i,raw in enumerate(inputs):
        np.testing.assert_allclose(agent.policy_input(raw).cpu(),
                                   torch.cat((raw,features[i]),dim=1).cpu(),rtol=0,atol=1e-7)
        for j,encoded in enumerate(features):
            residual = agent.pi(torch.cat((raw,encoded),dim=1))
            action = (agent.prior_action(raw)+residual).clamp(-1,1)
            commands[i,j] = air(action.cpu().numpy())
        np.testing.assert_allclose(commands[i,i],air(agent.act_det((held,actual)[i])),rtol=0,atol=.01)
    return commands


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    TABLES.mkdir(exist_ok=True,parents=True)
    days, held, actual = observations()
    rows = []
    for arm_id,arm in enumerate(ARMS):
        for seed in range(8):
            cmd = route_commands(old.load(arm,seed),held,actual)
            with np.load(old.root/f'e1212/v11_{seed}.npz') as ref:
                np.testing.assert_array_equal(ref['days'],days)
                assert ref['arms'][arm_id] == arm and ref['masks'][3] == 'measured'
                expected = ref['commands'][arm_id,3].reshape(33,5,95)[:,0,:][:,TIMES]
                np.testing.assert_allclose(cmd[1,1],expected,rtol=0,atol=.04)
            assert np.isfinite(cmd).all() and cmd.min() >= 0 and cmd.max() <= 9000
            np.savez_compressed(OUT/f'{arm}_{seed}.npz',commands=cmd,days=days,times=TIMES)
            direct = ((cmd[1,0]-cmd[0,0])+(cmd[1,1]-cmd[0,1]))/2
            encoded = ((cmd[0,1]-cmd[0,0])+(cmd[1,1]-cmd[1,0]))/2
            total = cmd[1,1]-cmd[0,0]
            np.testing.assert_allclose(direct+encoded,total,rtol=0,atol=1e-8)
            for idx,day in enumerate(days):
                stats = [metric(v[idx]) for v in (encoded,direct,total)
                         for metric in (np.mean,lambda x:np.abs(x).mean())]
                rows.append([arm,seed,'early' if idx<16 else 'late',day,*stats])
    daily = pd.DataFrame(rows,columns='arm seed period day encoded encoded_abs direct direct_abs total total_abs'.split())
    daily.to_csv(TABLES/'daily.csv',index=False)
    seeds = daily.drop(columns='day').groupby(['period','arm','seed']).mean()
    seeds.to_csv(TABLES/'seeds.csv')
    by_arm = seeds.encoded_abs.unstack('arm')
    diff = (by_arm.full-by_arm.frozen).unstack('period')
    diff['both_positive'] = (diff.early>0)&(diff.late>0)
    diff.to_csv(TABLES/'paired.csv')
    print(seeds.groupby(level=['period','arm']).mean().round(3))
    print(diff.round(3))
    print('both periods',int(diff.both_positive.sum()),'/ 8, gate >= 7')


if __name__ == '__main__':
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    main()
