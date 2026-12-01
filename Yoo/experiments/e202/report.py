"""Summarize paired date, model member and seed comparisons in the later period."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ['air','nh','do']


def read_days(path):
    with np.load(path) as z:
        assert z['air'].shape == z['nh4'].shape == z['max_do'].shape == (200, 95)
        assert np.isfinite([z[name] for name in ('air','nh4','max_do')]).all()
        assert np.all((z['air'] >= 0) & (z['air'] <= 9000))
        table = pd.DataFrame(dict(day=z['day'], member=z['member'],
                                  air=z['air'].sum(1, dtype=float)*.25,
                                  nh=(z['nh4']>4).sum(1)*15, do=(z['max_do']>2).sum(1)*15))
    assert len(table.drop_duplicates(['day','member'])) == 200
    assert table.groupby('day').size().eq(5).all() and set(table.member) == set(range(5))
    assert table.day.min() == '2021-10-01' and table.day.max() == '2021-11-09'
    return table.set_index(['day','member']).sort_index()


def report(out):
    rows = []
    for world in ('raw','refit'):
        for seed in range(10,15):
            folder = out/world/f's{seed}'
            selected = read_days(folder/'selected.npz')
            for ref in ('native','shield'):
                base = read_days(folder/f'{ref}.npz')
                pd.testing.assert_index_equal(selected.index, base.index)
                delta = (selected-base).mean()
                water = (delta[['nh','do']] < -1e-8 if ref=='native'
                         else delta[['nh','do']] <= 1e-8)
                rows.append(dict(world=world, seed=seed, reference=ref,
                                 **delta.to_dict(), passed=delta.air < -1e-6 and water.all()))
    table = pd.DataFrame(rows)
    table.to_csv(out/'contrasts.csv', index=False)
    both = table.groupby(['reference','seed']).passed.all().groupby('reference').sum()
    assert len(table)==20 and len(both)==2
    print(both.to_string())
    print(table.groupby(['reference','world'])[METRICS].mean().round(3).to_string())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    report(p.parse_args().out)
