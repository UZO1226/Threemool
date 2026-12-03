"""Check model outputs using FastDynamics, e1210 archive, and recorded inputs."""
import json
import numpy as np
import pandas as pd
from saturation import HERE, OUT, TABLES, old

def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)

def main():
    splits = json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']
    days = splits['train'][148:161] + splits['train'][168:188]
    assert len(days) == 33 and not set(days).intersection(splits['test'] + splits['val'])
    _, records = old.load_development(None)
    table = pd.read_csv(TABLES/'members.csv').set_index(['world', 'member'])
    for world, folder in old.WORLDS.items():
        dyn = old.fast.FastDynamics(folder/'surrogate.pkl')
        with np.load(OUT/f'{world}.npz') as z, np.load(old.root/f'e1210/{world}_0.npz') as archive:
            stored = archive['values'][6]
            assert archive['arms'][6] == 'record'
            np.testing.assert_array_equal(archive['days'], days)
            np.testing.assert_array_equal(z['day'], np.repeat(days, 5))
            np.testing.assert_array_equal(z['member'], np.tile(np.arange(5), len(days)))
            x, measured, post = z['features'], z['observations'], z['post']
            assert x.shape == (165, 95, 24)
            cap = float(z['cap'])
            close(post, stored[:, :, 1])
            close(x[:, 1:, 0], post[:, :-1])
            close(measured, np.stack([records[d]['state'][:-1] for d in z['day']]))
            close(x[:, 0, :5], measured[:, 0])
            close(x[:, :, 5:14], np.stack([records[d]['exo'][:-1] for d in z['day']]))
            zones = stored[:, :, :1] * np.stack([records[d]['frac'][:-1] for d in z['day']])
            close(x[:, :, 14:19], zones/1000)
            close(x[:, 1:, 19:], zones[:, :-1]/1000)
            close(x[:, 0, 19:], np.stack([records[d]['zone'][0] for d in z['day']])/1000)
            close(stored[:, :-1, 2], x[:, 1:, 2:5].max(-1))
            evaluated = np.repeat(z['member'], 95)
            for mode in ('native','measured','cap_native','cap_measured','mid_native','mid_measured'):
                features = x.copy()
                if 'measured' in mode:
                    features[:, :, :5] = measured
                if mode.startswith('cap'):
                    features[:, :, 0] = cap
                if mode.startswith('mid'):
                    for m in range(5):
                        thresholds = [v['num_threshold'] for trees in dyn.models[m][0]._predictors
                                      for tree in trees for v in tree.nodes
                                      if not v['is_leaf'] and v['feature_idx'] == 0]
                        peak = max(thresholds)
                        assert peak < cap
                        close(peak, table.loc[(world,m), 'last_split'])
                        features[m::5, :, 0] = (cap + peak)/2
                fast = dyn.predict(features.reshape(-1,24), evaluated)[:, 0].reshape(post.shape)
                close(fast, z[mode])
            for other in ('native','measured'):
                np.testing.assert_array_equal(z['cap_'+other], z['mid_'+other])
            close(np.clip(x[:, :, 0]+z['native'],0,cap),post)
            for m in range(5):
                active = (x[m::5, :, 0] == cap) & (stored[m::5, :, 1] == cap)
                assert (z['native'][m::5][active]>=0).all()
                n = int(active.sum())
                count = int((z['cap_measured'][m::5][active]>=0).sum())
                dates = int(active.any(1).sum())
                row = table.loc[(world,m)]
                assert (n, count, dates, bool(n and dates>=5 and count/n>=.5)) == (row.steps,row.persists,row.dates,row.qualifies)
                if n:
                    obs = measured[m::5, :, 0][active]
                    close([count/n, obs.mean(), (obs<=4).mean()], [row.fraction,row.observed_mean,row.observed_at_most_4])
        print(world, '95 transitions x 165 paths, six predicted deltas, split thresholds and all eligible counts verified')
    print('Qualifying members by world', table.qualifies.groupby(level=0).sum().to_dict())

if __name__ == '__main__':
    main()
