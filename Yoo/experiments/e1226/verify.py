"""Check all four saved paths by substituting only zs in the native actor."""
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from readout import ARMS, OUT, TABLES, TIMES, observations, old


@torch.no_grad()
def verify():
    days, held, actual = observations()
    saved_daily = pd.read_csv(TABLES/'daily.csv').set_index(['arm','seed','day'])
    differences = {}
    for arm in ARMS:
        for seed in range(8):
            agent = old.load(arm,seed)
            with np.load(OUT/f'{arm}_{seed}.npz') as source:
                np.testing.assert_array_equal(source['days'],days)
                np.testing.assert_array_equal(source['times'],TIMES)
                q = source['commands']
            for j,z_source in enumerate((held, actual)):
                z = agent.fixed_encoder.zs(agent._t(agent.obs_normalizer(z_source)))
                with patch.object(agent.fixed_encoder,'zs',return_value=z):
                    for i,x in enumerate((held, actual)):
                        native = agent.act_det(x).astype(float).ravel()
                        np.testing.assert_allclose(4500*(1+native),q[i,j].ravel(),atol=.01,rtol=0)
            interaction = q[1,1]-q[0,1]-q[1,0]+q[0,0]
            encoded = q[0,1]-q[0,0]+interaction/2
            direct = q[1,0]-q[0,0]+interaction/2
            for key,values in [('encoded',encoded),('direct',direct),('total',q[1,1]-q[0,0])]:
                stored = saved_daily.loc[(arm,seed)].reindex(days)
                np.testing.assert_allclose(stored[key],values.mean(1))
                np.testing.assert_allclose(stored[key+'_abs'],abs(values).mean(1))
            differences[arm,seed] = np.array([abs(encoded[:16]).mean(),abs(encoded[16:]).mean()])
    pairs = pd.read_csv(TABLES/'paired.csv').set_index('seed')
    for seed in range(8):
        diff = differences['full',seed]-differences['frozen',seed]
        np.testing.assert_allclose(pairs.loc[seed,['early','late']].to_numpy(dtype=float),diff)
        assert bool(pairs.loc[seed,'both_positive']) == (diff>0).all()
    print(f'Native actor verified on 4 paths x 16 checkpoints x {len(actual)} observations.')
    print('Daily signed and absolute contributions and paired gate verified:',int(pairs.both_positive.sum()),'/ 8.')


if __name__ == '__main__':
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    verify()
