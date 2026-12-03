"""Recompute budgets and gates, then replay saved actions with the sklearn dynamics."""
import json
import numpy as np
import pandas as pd
import torch
from ensemble import HERE, OUT, TABLES, old

def score(air,n,d):
    return [air.sum()*.25/5, np.count_nonzero(n>4)*3, np.count_nonzero(d>2)*3]

@torch.no_grad()
def main():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    split = json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']
    days = [split['train'][i] for i in range(148,188) if not 161 <= i < 168]
    assert len(days) == 33 and not set(days)&set(split['val']+split['test'])
    _, records = old.load_development(None)
    daily = pd.read_csv(TABLES/'daily.csv').set_index(['world','group','arm','day'])
    contrasts = pd.read_csv(TABLES/'contrasts.csv').set_index(['world','group','arm','ref'])
    assert len(daily)==528 and len(contrasts)==12 and daily.index.is_unique and contrasts.index.is_unique
    for world,folder in old.WORLDS.items():
        simulator = old.fast.Dynamics(folder/'surrogate.pkl')
        for offset,group in enumerate(['even','odd']):
            seeds = list(range(offset,8,2))
            levels = {}
            for arm in ['full','frozen']:
                members = []
                for seed in seeds:
                    with np.load(old.root/f'e174/main/{arm}/seed_{seed}/{world}_off.npz') as z:
                        by_date = []
                        for day in days:
                            rows = z['day']==day
                            np.testing.assert_equal(z['member'][rows],range(5))
                            by_date.append(score(*[z[key][rows] for key in ('air','nh4','do')]))
                        members.append(by_date)
                levels[arm+'_members'] = np.mean(members,axis=0)
                with np.load(OUT/f'{world}_{group}_{arm}.npz') as z:
                    np.testing.assert_equal(z['day'],np.repeat(days,5))
                    np.testing.assert_equal(z['member'],np.tile(np.arange(5),33))
                    np.testing.assert_equal(z['seeds'],seeds)
                    paths, proposed = z['values'], z['proposals']
                assert paths.shape==(165,95,3) and proposed.shape==(4,165,95)
                np.testing.assert_allclose(paths[:,:,0],sum(proposed)/4,atol=1e-8,rtol=0)
                levels[arm] = np.array([score(*path.transpose(2,0,1)) for path in paths.reshape(33,5,95,3)])
                # Replay both ends of the date span on different process members.
                env = old.HistoryEnv({d:records[d] for d in [days[0],days[-1]]}, simulator)
                obs = env.reset([(days[0],0),(days[-1],4)])
                agents = [old.load(arm,s) for s in seeds]
                for t in range(95):
                    for j,agent in enumerate(agents):
                        norm = agent._t(agent.obs_normalizer(obs))
                        act = agent.dist(norm).mean.clamp(-1,1).cpu().numpy().ravel().astype(float)
                        np.testing.assert_allclose(4500*(1+act),proposed[j,[0,-1],t],atol=.05,rtol=0)
                    obs,_,_,done,_ = env.step(paths[[0,-1],t,0]/4500-1)
                    np.testing.assert_allclose(env.state[:,0],paths[[0,-1],t,1],atol=1e-8,rtol=0)
                    np.testing.assert_allclose(env.state[:,2:].max(1),paths[[0,-1],t,2],atol=1e-8,rtol=0)
                assert done
            for arm,values in levels.items():
                for day,row in zip(days,values):
                    np.testing.assert_allclose(daily.loc[world,group,arm,day].values,row)
            for a,b in [('full','full_members'),('frozen','frozen_members'),('full','frozen')]:
                x,y = levels[a],levels[b]
                deltas=x.mean(0)-y.mean(0)
                change=100*deltas[0]/y[:,0].mean()
                passed=(change<=-1 and deltas[1]<=0 and deltas[2]<=0)
                count=sum(u[0]<=.99*v[0] and u[1]<=v[1] and u[2]<=v[2] for u,v in zip(x,y))
                check=contrasts.loc[world,group,a,b]
                np.testing.assert_allclose(check.iloc[:5].astype(float),[change,*deltas,count],atol=1e-7)
                assert check.passed==passed
    print('Verified 1320 ensemble paths, 125400 executed action means, 528 daily rows, 12 contrasts. Independent sklearn replay and member checkpoint verification on 16 full paths.')

if __name__ == '__main__':
    main()
