"""Paired reanalysis of the four frozen ABAC trajectories."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e156'))
from components import daily_values

METRICS = ('nh4_pp', 'do_pp', 'cost_count', 'air_m3')
DATES = np.arange('2021-11-10', '2021-12-20', dtype='datetime64[D]')


def block_indices(n):
    starts = np.random.default_rng(0).integers(n, size=(10000, (n + 4) // 5))
    return ((starts[:, :, None] + np.arange(5)) % n).reshape(10000, -1)[:, :n]


def contrasts(root):
    by_world = {}
    for world in ('v11', 'past148'):
        v11 = daily_values(root / 'e155/main' / f'log_val_{world}_abac_shield_1000.npz')
        past = daily_values(root / 'e156/main' / f'log_val_{world}_abac_shield-past148.npz')
        diff = v11 - past if world == 'v11' else past - v11
        diff[:2] *= 100 / 95
        by_world[world] = diff
    by_world['equal_weight'] = (by_world['v11'] + by_world['past148']) / 2
    return by_world


def main(root, out):
    data = contrasts(root)
    indices = block_indices(len(DATES))
    out.mkdir(exist_ok=False)
    with (out / 'daily.csv').open('w') as daily, (out / 'contrasts.csv').open('w') as totals:
        rows, stats = csv.writer(daily), csv.writer(totals)
        rows.writerow(('world', 'date', *METRICS))
        stats.writerow(('world', 'metric', 'mean', 'lo95', 'hi95'))
        for world, values in data.items():
            rows.writerows((world, str(day), *v) for day, v in zip(DATES, values.T))
            for metric, series in zip(METRICS, values):
                lo, hi = np.percentile(series[indices].mean(axis=1), [2.5, 97.5])
                stats.writerow((world, metric, series.mean(), lo, hi))
                print(f'{world} {metric}: {series.mean():.6f} [{lo:.6f}, {hi:.6f}]')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/home/jio/fcsrl_src/results'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.root, args.out)
