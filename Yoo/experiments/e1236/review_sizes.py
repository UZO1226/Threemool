"""Reconstruct the three- and four-member comparisons from the source trajectories."""
from itertools import product
import numpy as np
import pandas as pd
from omit import old, native, GROUPS, HERE, OUT, allowed_days


def metrics(paths):
    return np.array([paths[:,:,0].sum(1).mean() / 4,
                     (paths[:,:,1] > 4).sum(1).mean() * 15,
                     (paths[:,:,2] > 2).sum(1).mean() * 15])


def relative(value, base):
    diff = value - base
    diff[0] *= 100 / base[0]
    return diff


def main():
    episodes = list(product(allowed_days(), range(5)))
    rows = []
    for world in old.WORLDS:
        for group, seeds in GROUPS.items():
            solo = {s: metrics(native('full', s, world, episodes)) for s in seeds}
            with np.load(old.root / f'e1218/{world}_{group}_full.npz') as z:
                assert list(zip(z['day'], z['member'])) == episodes
                full = metrics(z['values'])
            four_gain = relative(full, np.mean(list(solo.values()), axis=0))
            for omit in seeds:
                kept = [s for s in seeds if s != omit]
                with np.load(OUT / f'{world}_omit{omit}.npz') as z:
                    assert list(zip(z['day'], z['member'])) == episodes
                    np.testing.assert_equal(z['seeds'], kept)
                    trio = metrics(z['values'])
                three_gain = relative(trio, np.mean([solo[s] for s in kept], axis=0))
                rows.append([world, group, omit, *four_gain, *three_gain, *(trio-full)])
    df = pd.DataFrame(rows, columns='world group omit four_air four_nh four_do three_air three_nh three_do air_diff nh_diff do_diff'.split())
    df.to_csv(HERE/'review_sizes.csv', index=False)
    print(df.groupby(['world','group'],sort=False).mean().iloc[:,1:7].round(3))
    print('NH and air gain smaller:', (df.three_nh>df.four_nh).sum(), (df.three_air>df.four_air).sum())
    print('air worse, NH worse, both worse, both better:', (df.air_diff>0).sum(), (df.nh_diff>0).sum(),
          ((df.air_diff>0)&(df.nh_diff>0)).sum(), ((df.air_diff<0)&(df.nh_diff<0)).sum())


if __name__ == '__main__':
    main()
