"""Check the member identities, budgets, gates, and sampled dynamics independently."""
from itertools import product
import json
import numpy as np
import pandas as pd
import torch
from omit import HERE, OUT, old


def totals(values, selected):
    sub = values[selected]
    return np.array([sub[:,:,0].sum() * .25, (sub[:,:,1] > 4).sum() * 15,
                     (sub[:,:,2] > 2).sum() * 15]) / len(sub)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    split = json.loads((HERE.parent / 'e30/data_manifest.json').read_text())['splits']
    days = [split['train'][i] for i in range(148,188) if i not in range(161,168)]
    assert len(days) == 33 and not set(days) & set(split['val'] + split['test'])
    episodes = list(product(days, range(5)))
    _, records = old.load_development(None)
    table = pd.read_csv(HERE / 'scores.csv').set_index(['world','group','omitted','period'])
    assert len(table) == 48 and table.index.is_unique
    for world, folder in old.WORLDS.items():
        dynamics = old.fast.Dynamics(folder / 'surrogate.pkl')
        for omit in range(8):
            group = 'odd' if omit % 2 else 'even'
            kept = [s for s in range(omit % 2,8,2) if s != omit]
            with np.load(OUT / f'{world}_omit{omit}.npz') as archive:
                assert int(archive['omitted']) == omit
                np.testing.assert_equal(archive['seeds'], kept)
                assert list(zip(archive['day'], archive['member'])) == episodes
                x, proposals = archive['values'], archive['proposals']
            assert x.shape == (165,95,3) and proposals.shape == (3,165,95)
            np.testing.assert_allclose(x[:,:,0], proposals.sum(0)/3, atol=1e-8, rtol=0)
            individual = []
            for seed in kept:
                with np.load(old.root / f'e174/main/full/seed_{seed}/{world}_off.npz') as z:
                    mask = np.isin(z['day'], days)
                    assert list(zip(z['day'][mask], z['member'][mask])) == episodes
                    individual.append(np.stack([z[k][mask] for k in ['air','nh4','do']], axis=2))
            with np.load(old.root / f'e1218/{world}_{group}_full.npz') as z:
                assert list(zip(z['day'], z['member'])) == episodes
                parent = z['values']
            for phase, selection in [('all',slice(None)), ('early',slice(80)), ('late',slice(80,None))]:
                trio, four = [totals(a, selection) for a in (x,parent)]
                solo = np.mean([totals(a, selection) for a in individual], axis=0)
                row = table.loc[(world,group,omit,phase)]
                expected = [*trio,*solo,*four,100*(trio[0]-solo[0])/solo[0],*(trio-solo)[1:],*(trio-four)]
                np.testing.assert_allclose(row.iloc[:-1].astype(float), expected, atol=1e-7, rtol=1e-12)
                assert row.passed == (trio[0] <= .99*solo[0] and trio[1]<=solo[1] and trio[2]<=solo[2])
            sample = [0,-1]
            env = old.HistoryEnv({d:records[d] for d in (days[0],days[-1])}, dynamics)
            obs = env.reset([episodes[i] for i in sample])
            agents = [old.load('full', s) for s in kept]
            for t in range(95):
                for j, agent in enumerate(agents):
                    normalized = agent._t(agent.obs_normalizer(obs))
                    cmd = agent.dist(normalized).mean.clamp(-1,1).cpu().numpy().ravel().astype(float)
                    np.testing.assert_allclose(proposals[j,sample,t], 4500*(1+cmd), rtol=0, atol=.05)
                obs,_,_,done,_ = env.step(x[sample,t,0]/4500-1)
                np.testing.assert_allclose(x[sample,t,1], env.state[:,0], atol=1e-8, rtol=0)
                np.testing.assert_allclose(x[sample,t,2], env.state[:,2:].max(1), atol=1e-8, rtol=0)
            assert done
    print('Verified all 2640 paths, 250800 executed means, 48 rows and gates. Independent sklearn replay and three checkpoint proposals on 32 paths.')


if __name__ == '__main__':
    main()
