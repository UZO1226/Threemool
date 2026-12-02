"""Paired comparisons using seeds as the sampling unit within each fixed period."""
import json

import numpy as np
import pandas as pd

from masked_policy import HERE, OUT, ROOT, T, UPDATES, evaluation
from evaluate_five import CONDITIONS

METRICS = list(T.rules.COLS)


def seed_rows(split, seed):
    rows = []
    with np.load(OUT / f'seed{seed}/{split}.npz') as z, np.load(
        ROOT / f'e1093/seed{seed}/{split}.npz') as original, np.load(
        ROOT / f'e1094/seed{seed}/{split}.npz') as post:
        for other in (original, post):
            for key in ('day', 'member', 'draws'):
                np.testing.assert_array_equal(z[key], other[key])
        late_rank, = np.flatnonzero((post['policy'] == 'five_frozen') & (post['mode'] == 'rank'))
        pairs = [evaluation.reference(split, d, z['day'][::5]) for d in z['draws']]
        neutral, rule = (np.stack(arr) for arr in zip(*pairs))
        metrics, flags = z['metrics'], z['decisions']
        baseline = original['metrics']
        for i, update in enumerate(UPDATES):
            arms = {'trained': metrics[:, i], 'unmasked': baseline[:, i], '002': rule}
            if update == 240:
                arms['posthoc'] = post['metrics'][:, late_rank]
            for arm, vals in arms.items():
                mean = T.rules.relative(vals, neutral).mean((0, 1))
                row = dict(split=split, seed=seed, update=update, arm=arm,
                           **dict(zip(METRICS, mean)), passed=bool(T.rules.physical(mean)))
                if arm == 'trained':
                    elig, act = flags[:, i, ..., 0].astype(bool), flags[:, i, ..., 1]
                    row['first_cut'] = (act[:, 0] == 0).mean()
                    row['later_unrestricted_cut'] = (act[:, 1:][~elig[:, 1:]] == 0).mean()
                    row['outside_cut'] = (act[~elig] == 0).mean()
                rows.append(row)
    return rows


def summarize():
    df = pd.DataFrame(row for split in CONDITIONS for seed in range(16) for row in seed_rows(split, seed))
    df.to_csv(HERE / 'scores.csv', index=False)
    summary = df.groupby(['split', 'update', 'arm']).agg(**{k:(k, 'mean') for k in
                 METRICS + ['outside_cut', 'first_cut', 'later_unrestricted_cut']}, passes=('passed', 'sum'))
    summary.to_csv(HERE / 'summary.csv')
    idx = np.random.default_rng(1095).integers(16, size=(10000, 16))
    contrasts = []
    final = df[df['update'] == 240]
    for split, data in final.groupby('split'):
        for control in ('002', 'posthoc', 'unmasked'):
            for col in METRICS + ['passed']:
                t = data.pivot(index='seed', columns='arm', values=col).sort_index().astype(float)
                dif = (t['trained'] - t[control]).to_numpy()
                lo, hi = np.quantile(dif[idx].mean(1), [.025, .975])
                contrasts.append(dict(split=split, control=control, metric=col, mean=dif.mean(), lo=lo, hi=hi))
    contrast = pd.DataFrame(contrasts).set_index(['split', 'control', 'metric'])
    contrast.to_csv(HERE / 'contrasts.csv')
    checks = []
    for split in ('dev_raw', 'dev_refit'):
        passes = summary.xs((split, 'trained'), level=('split', 'arm')).passes
        delta = contrast.loc[split, '002']
        air = delta.loc['save_pct']
        checks.append(dict(split=split, robust=bool(passes.min() >= 8), low=bool(passes.max() < 4),
                           air=bool(air['mean'] >= .25 and air.lo > 0),
                           upper_low=bool(air.hi < .25), water=bool((delta.loc[METRICS[1:], 'mean'] <= 0).all())))
    if all(r['robust'] and r['air'] and r['water'] for r in checks):
        verdict = '기준 규칙 대비 동시 개선'
    elif all(r['robust'] and r['upper_low'] for r in checks):
        verdict = '네 시점 통과, 목표 절감 미달'
    elif any(r['low'] for r in checks):
        verdict = '네 시점에서 동시 통과 부족'
    else:
        verdict = '사전 기준으로 판정 불확실'
    (HERE / 'verdict.json').write_text(json.dumps(dict(verdict=verdict, checks=checks),
                                                  ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    summarize()
