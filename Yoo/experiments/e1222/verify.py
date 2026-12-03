"""Reconstruct the two sums from fitted trees, archived replay and actual next sensor readings."""
import numpy as np
import pandas as pd
from drift import OUT, SOURCE, TABLES, old


def check():
    _, records = old.load_development(None)
    paths = pd.read_csv(TABLES/'paths.csv').set_index(['world','member','day','period'])
    rows = pd.read_csv(TABLES/'members.csv').set_index(['world','member','period'])
    assert paths.index.is_unique and rows.index.is_unique
    visited = set()
    for world, folder in old.WORLDS.items():
        model = old.fast.FastDynamics(folder/'surrogate.pkl')
        with np.load(SOURCE/f'{world}.npz') as inp, np.load(OUT/f'{world}.npz') as out:
            obs = np.stack([records[d]['state'] for d in inp['day']])
            features = inp['features']
            member = np.repeat(inp['member'],95)
            features[:,:,:5] = obs[:,:-1]
            pred = model.predict(features.reshape(-1,24), member)[:,0].reshape(-1,95)
            local_error = np.clip(obs[:,:-1,0]+pred,0,model.hi[0])-obs[:,1:,0]
            archive = old.root/f'e1210/{world}_0.npz'
            with np.load(archive) as source:
                assert source['arms'][6] == 'record'
                nh4 = source['values'][6,:,:,1]
            expected = nh4 - obs[:,1:,0]
            direct = np.add.accumulate(local_error,axis=1)
            for k, arr in [('direct',direct), ('feedback',expected-direct), ('error',expected)]:
                np.testing.assert_allclose(out[k],arr,rtol=0,atol=1e-11)
            for i, (day,m) in enumerate(zip(inp['day'], inp['member'])):
                hit = np.flatnonzero(nh4[i]==model.hi[0])
                indices = {'6h':23,'12h':47,'end':94}
                if len(hit):
                    indices['entry'] = hit[0]
                for period,t in indices.items():
                    key = (world,m,day,period)
                    visited.add(key)
                    row = paths.loc[key]
                    np.testing.assert_allclose(row[['direct','feedback','error','steps']],
                        [direct[i,t],expected[i,t]-direct[i,t],expected[i,t],t+1],atol=1e-11,rtol=0)
            print(world, 'verified 15675 real-input and native transitions')
    assert visited == set(paths.index)
    grouped = paths.groupby(level=['world','member','period'])
    np.testing.assert_array_equal(grouped.size(),rows.sort_index().dates)
    np.testing.assert_allclose(grouped[['direct','feedback','error']].mean(),rows.sort_index()[['direct','feedback','error']])
    noon = rows.xs('12h',level='period')
    print('verified',len(paths),'path endpoints and', len(rows),'member aggregates')
    print('qualifying', ((noon.error>0)&(2*noon.feedback>noon.error)).groupby(level='world').sum().to_dict())


if __name__ == '__main__':
    check()
