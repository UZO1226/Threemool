"""Rebuild delayed observations, totals and policy proposals using saved executed paths."""
import json
from itertools import product
import numpy as np
import pandas as pd
import torch
from delay import HERE, OUT, old


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    split = json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']
    days = [split['train'][i] for i in range(148,188) if i not in range(161,168)]
    assert len(days)==33 and not set(days)&set(split['val']+split['test'])
    episodes = list(product(days,range(5)))
    _, records = old.load_development(None)
    table = pd.read_csv(HERE/'scores.csv').set_index(['world','seed','period'])
    assert table.index.is_unique and len(table)==48
    for world,folder in old.WORLDS.items():
        slow = old.fast.Dynamics(folder/'surrogate.pkl')
        env = old.HistoryEnv({d:records[d] for d in days},slow)
        start = env.reset(episodes)[:,0].clip(0,10)
        for seed in range(8):
            with np.load(OUT/f'{world}_{seed}.npz') as z:
                assert str(z['world'])==world and int(z['seed'])==seed
                np.testing.assert_equal(z['arms'], ['fresh','hold','trend'])
                assert list(zip(z['day'],z['member']))==episodes
                values=z['values']
            assert values.shape==(3,165,95,5)
            a,nh,do,measured,used = np.moveaxis(values,-1,0)
            initial = np.broadcast_to(start[None,:,None],(3,165,1))
            sensor = np.concatenate([initial,nh[:,:,:-1].astype(np.float32).clip(0,10)],axis=2)
            def lag(k):
                return np.concatenate([np.repeat(initial,k,axis=2),sensor[:,:,:-k]],axis=2)
            prev,two,four = lag(1),lag(2),lag(4)
            expected = np.stack([sensor[0],prev[1],(2*prev[2]-two[2]).clip(0,10)])
            np.testing.assert_array_equal(sensor,measured)
            np.testing.assert_array_equal(expected,used)
            for period,ix in [('all',slice(None)),('early',slice(80)),('late',slice(80,None))]:
                count=len(episodes[ix])
                volumes=a[:,ix].sum((1,2))*.25/count
                n=(nh[:,ix]>4).sum((1,2))*15/count
                d=(do[:,ix]>2).sum((1,2))*15/count
                err=np.abs(sensor[:,ix]-expected[:,ix]).mean((1,2),dtype=np.float64)
                row=table.loc[world,seed,period]
                np.testing.assert_allclose(row.iloc[:-1].astype(float),[*volumes,*n,*d,*err,
                    100*(volumes[2]-volumes[1])/volumes[1],n[2]-n[1],d[2]-d[1]],rtol=0,atol=1e-7)
                assert row.passed==(volumes[2]<=.99*volumes[1] and n[2]<=n[1] and d[2]<=d[1])
            sample=[0,-1]
            obs=env.reset([episodes[i] for i in sample]*3)
            agent=old.load('full',seed)
            for t in range(95):
                use=expected[:,sample,t].ravel()
                obs[:,0]=use
                obs[:,11]=use-prev[:,sample,t].ravel()
                obs[:,12]=use-four[:,sample,t].ravel()
                normalized=agent._t(agent.obs_normalizer(obs))
                cmd=agent.dist(normalized).mean.clamp(-1,1).cpu().numpy().ravel().astype(float)
                actual=a[:,sample,t].ravel()
                np.testing.assert_allclose(4500*(1+cmd),actual,atol=.05,rtol=0)
                obs,_,_,done,_=env.step(actual/4500-1)
                np.testing.assert_allclose(env.state[:,0],nh[:,sample,t].ravel(),rtol=0,atol=1e-8)
                np.testing.assert_allclose(env.state[:,2:].max(1),do[:,sample,t].ravel(),rtol=0,atol=1e-8)
            assert done
    print('Verified 7920 paths and 752400 observations, every budget and all 48 rows. Independently replayed 96 paths including policy proposals and sklearn dynamics.')


if __name__=='__main__':
    main()
