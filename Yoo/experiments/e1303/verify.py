"""Recover date and endpoint summaries from the stored branch paths."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

out = Path(os.getenv('E1303_OUT', '/home/jio/fcsrl_src/results/e1303'))
daily = pd.read_csv(out / 'daily.csv').set_index(['model', 'arm', 'day'])
effects = pd.read_csv(out / 'effects.csv').set_index(['model', 'arm', 'comparator', 'metric'])
endpoints = pd.read_csv(out / 'endpoints.csv').set_index(['model', 'arm', 'comparator', 'horizon', 'metric'])
assert (len(daily), len(effects), len(endpoints)) == (270, 12, 36)
for model in ('legacy', 'mapped'):
    with np.load(out / f'{model}.npz') as z:
        q, days, blocks = z['quality'], z['days'], z['blocks']
        assert list(z['arms']) == ['U', 'P', 'S'] and len(set(days)) == 45
    rng = np.random.default_rng(0)
    draws = np.concatenate([rng.choice(np.flatnonzero(blocks == k), (3000, sum(blocks == k))) for k in sorted(set(blocks))], axis=1)
    for metric, column, limit in [('nh4', 0, 4), ('max_do', 1, 2)]:
        values = q[..., column]
        hits = np.greater(values, limit)
        minutes = np.count_nonzero(hits, axis=(2, 3, 4)) * (15 / (5*84))
        for a, name in enumerate(('U', 'P', 'S')):
            got = [daily.loc[(model, name, d), metric+'_minutes'] for d in days]
            np.testing.assert_allclose(got, minutes[a], atol=1e-12)
        for a, b in [(1, 0), (2, 0), (2, 1)]:
            delta = minutes[a] - minutes[b]
            means = delta[draws].mean(1)
            key = (model, 'UPS'[a], 'UPS'[b])
            np.testing.assert_allclose(effects.loc[(*key, metric)], [delta.mean(), *np.quantile(means, [.025, .975])], atol=1e-12)
            for h in (1, 4, 12):
                c = values[..., h-1].mean((1, 2, 3))
                p = hits[..., h-1].mean((1, 2, 3))*100
                np.testing.assert_allclose(endpoints.loc[(*key, h, metric)], [c[a]-c[b], p[a]-p[b]], atol=1e-12)
print('270 date rows, 12 contrasts with paired intervals, 36 endpoint rows verified')
