"""Rebuild commands from raw trajectories and reconstruct the contrasts independently."""
from itertools import product
import json
import numpy as np
import pandas as pd
from mean_schedule import HERE, OUT, old


def from_steps(paths):
    return np.stack([paths[:,:,0].sum(1)/4,
                     (paths[:,:,1]>4).sum(1)*15, (paths[:,:,2]>2).sum(1)*15], axis=1)


def main():
    split = json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']
    days = [split['train'][i] for i in range(148,188) if not 161 <= i < 168]
    assert len(days)==33 and not set(days)&set(split['val']+split['test'])
    episodes = list(product(days, range(5)))
    _, records = old.load_development(None)
    frame = pd.read_csv(HERE/'scores.csv').set_index(['world','group','arm','ref','period'])
    assert frame.index.is_unique and len(frame)==36
    for world, folder in old.WORLDS.items():
        dynamics = old.fast.Dynamics(folder/'surrogate.pkl')
        for parity,group in enumerate(['even','odd']):
            seeds = list(range(parity,8,2))
            solos = []
            for s in seeds:
                with np.load(old.root/f'e174/main/full/seed_{s}/{world}_off.npz') as z:
                    mask = np.isin(z['day'],days)
                    assert list(zip(z['day'][mask],z['member'][mask]))==episodes
                    solos.append(np.stack([z[k][mask] for k in ['air','nh4','do']], axis=-1))
            with np.load(old.root/f'e1218/{world}_{group}_full.npz') as z:
                assert list(zip(z['day'],z['member']))==episodes
                parent = z['values']
            with np.load(OUT/f'{world}_{group}.npz') as z:
                np.testing.assert_equal(z['seeds'],seeds)
                assert list(zip(z['day'],z['member']))==episodes
                np.testing.assert_equal(z['arms'], ['mean_schedule','ensemble','mean_matched','ensemble_matched'])
                path = z['values']
            assert path.shape==(4,165,95,3)
            mean = sum(p[:,:,0] for p in solos)/4
            a,b = mean.sum(1),parent[:,:,0].sum(1)
            np.testing.assert_allclose(path[0,:,:,0], mean, atol=1e-8, rtol=0)
            np.testing.assert_allclose(path[1], parent, atol=1e-8, rtol=0)
            for i,src,total in [(2,mean,a),(3,parent[:,:,0],b)]:
                expected = src*(np.minimum(a,b)/total)[:,None]
                np.testing.assert_allclose(path[i,:,:,0], expected, atol=1e-8, rtol=0)
            np.testing.assert_allclose(path[2,:,:,0].sum(1)/4,path[3,:,:,0].sum(1)/4,atol=1e-6,rtol=0)
            levels = {name:from_steps(x) for name,x in zip(['mean_schedule','ensemble','mean_matched','ensemble_matched'],path)}
            levels['solo'] = sum(from_steps(p) for p in solos)/4
            for arm,ref in [('mean_schedule','solo'), ('ensemble','mean_schedule'), ('ensemble_matched','mean_matched')]:
                for period,sel in [('all',slice(None)),('early',slice(80)),('late',slice(80,None))]:
                    x,y = levels[arm][sel],levels[ref][sel]
                    diff = x.mean(0)-y.mean(0)
                    n = ((x-y).reshape(-1,5,3).sum(1)[:,1:]<0).all(1).sum()
                    row = frame.loc[(world,group,arm,ref,period)]
                    np.testing.assert_allclose(row.iloc[:-1].astype(float),[*x.mean(0),*y.mean(0),*diff,n],rtol=0,atol=1e-7)
                    assert row.both == (diff[1:]<0).all()
            env = old.HistoryEnv({d:records[d] for d in [days[0],days[-1]]}, dynamics)
            env.reset([episodes[0],episodes[-1]]*4)
            sample = path[:,[0,-1]].reshape(8,95,3)
            for t in range(95):
                _,_,_,done,_ = env.step(sample[:,t,0]/4500-1)
                np.testing.assert_allclose(env.state[:,0],sample[:,t,1],atol=1e-8,rtol=0)
                np.testing.assert_allclose(env.state[:,2:].max(1),sample[:,t,2],atol=1e-8,rtol=0)
            assert done
    print('Verified all 2640 replay paths, per-path budgets, 36 comparisons and independent sklearn dynamics on 32 full paths.')


if __name__ == '__main__':
    main()
