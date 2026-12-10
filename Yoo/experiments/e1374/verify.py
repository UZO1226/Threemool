"""Rebuild all date-level statistics from measured simulator concentrations and flow."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=Path('/home/jio/fcsrl_src/results'))
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
dates = pd.date_range('2021-11-10', periods=40).strftime('%Y-%m-%d')
cells = {}
for evaluator in ('past148', 'v11'):
    for shield, filename in (
        ('past148', f'e156/main/log_val_{evaluator}_abac_shield-past148.npz'),
        ('v11', f'e155/main/log_val_{evaluator}_abac_shield_1000.npz'),
    ):
        records = []
        with np.load(args.root / filename) as z:
            for day in dates:
                sel = z['day'] == day
                np.testing.assert_array_equal(np.sort(z['member'][sel]), np.arange(5))
                nh4 = (z['nh4'][sel] > 4).sum()
                do = (z['do'][sel] > 2).sum()
                records.append([100 * nh4 / 475, 100 * do / 475, (nh4 + do) / 5, z['air'][sel].sum() / 20])
        cells[evaluator, shield] = np.array(records)

v11 = cells['v11', 'v11'] - cells['v11', 'past148']
past = cells['past148', 'past148'] - cells['past148', 'v11']
daily = pd.read_csv(args.out / 'daily.csv').set_index(['world', 'date'])
summary = pd.read_csv(args.out / 'contrasts.csv').set_index(['world', 'metric'])
assert daily.shape == (120, 4) and summary.shape == (12, 3)
starts = np.random.default_rng(0).integers(40, size=(10000, 8))
for world, values in [('v11', v11), ('past148', past), ('equal_weight', (v11 + past) / 2)]:
    np.testing.assert_allclose(daily.loc[world].loc[dates], values, atol=1e-8, rtol=0)
    blocks = sum(np.roll(values, -i, axis=0) for i in range(5))
    samples = blocks[starts].sum(axis=1) / 40
    summary_expected = np.vstack([values.mean(0), np.percentile(samples, [2.5, 97.5], axis=0)]).T
    np.testing.assert_allclose(summary.loc[world].loc[daily.columns], summary_expected, atol=1e-8, rtol=0)
print('Verified thresholds, flow, 120 paired date rows, 12 contrasts and both endpoints of every interval.')
