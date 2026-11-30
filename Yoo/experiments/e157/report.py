"""Build paired summaries directly from completed trajectories and e155 controls."""
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e157.evaluate import ARMS, HERE, METRICS, MODELS, OUTPUT, ref, reference_log


def daily(path, day_ids, members):
    with np.load(path) as log:
        np.testing.assert_array_equal(log['day'], day_ids)
        np.testing.assert_array_equal(log['member'], members)
        air, nh4, do = (log[k] for k in ('air', 'v_nh4', 'v_do'))
        assert air.shape == nh4.shape == do.shape == (200, 95)
        assert np.isfinite(air).all() and np.logical_and(air >= 0, air <= ref.DE.AIR_MAX + .001).all()
        assert np.isin(nh4, [0, 1]).all() and np.isin(do, [0, 1]).all()
        totals = np.column_stack((air.sum(1) * ref.DE.STEP_H, nh4.mean(1) * 100,
                                  do.mean(1) * 100, (nh4 + do).sum(1)))
        return np.array([totals[day_ids == day].mean(0) for day in np.unique(day_ids)])


def write_csv(name, rows):
    with (HERE / name).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    with np.load(reference_log('v11', 0, 'shield')) as baseline:
        days, members = baseline['day'], baseline['member']
    assert len(np.unique(days)) == 40
    assert all(set(members[days == d]) == set(range(5)) for d in np.unique(days))
    rows, paired, by_seed = [], [], []
    for ev in MODELS:
        arms = {}
        for arm in ('none', 'risk', 'shield', *ARMS, 'actor_shield', 'actor_cut_only'):
            data = []
            for seed in ref.SEEDS:
                if arm in (*ARMS, 'actor_cut_only'):
                    path = OUTPUT / f'{ev}_{seed}_{arm}.npz'
                elif arm == 'actor_shield':
                    path = reference_log(ev, seed, 'shield', 'fcsrl_actor')
                else:
                    path = reference_log(ev, seed, arm)
                data.append(daily(path, days, members))
            arms[arm] = np.stack(data)
            rows.append(dict(model=ev, arm=arm, **dict(zip(METRICS, arms[arm].mean(axis=(0, 1))))))
        comparisons = [(arm, 'shield') for arm in ARMS]
        comparisons += [('actor_cut_only', other) for other in ('actor_shield', 'cut_only', 'shield')]
        for arm, other in comparisons:
            difference = arms[arm] - arms[other]
            for seed, m in zip(ref.SEEDS, difference.mean(axis=1)):
                by_seed.append(dict(model=ev, arm=arm, reference=other, seed=seed, **dict(zip(METRICS, m))))
            for key, values in zip(METRICS, difference.mean(axis=0).T):
                lo, hi = ref.block_ci(values, np.random.default_rng(0))
                paired.append(dict(model=ev, arm=arm, reference=other, metric=key, delta=values.mean(), lower=lo, upper=hi))
    write_csv('means.csv', rows)
    write_csv('differences.csv', paired)
    write_csv('seeds.csv', by_seed)
    for r in rows:
        print(r['model'], r['arm'], *[round(r[k], 3) for k in METRICS])
    for r in paired:
        if r['arm'] == 'cut_only':
            print(r['model'], r['metric'], *[round(r[k], 3) for k in ('delta', 'lower', 'upper')])


if __name__ == '__main__':
    main()
