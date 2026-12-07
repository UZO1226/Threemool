"""Recalculate each published candidate label directly from member trajectories."""
import csv
from pathlib import Path
import sys

import numpy as np

source = Path(sys.argv[1])
with (source / 'branches.csv').open() as stream:
    table = {(r['day'], int(r['start']), int(r['candidate'])): r for r in csv.DictReader(stream)}
assert len(table) == 660
for start in (0, 24, 48, 72):
    for world in ('v11', 'past148'):
        with np.load(source / f'{world}_{start}.npz') as data:
            days, index, base = data['day'], data['mapping'], data['baseline']
            paths, first = data['paths'], data['first']
            assert paths.shape[1:] == (95 - start, 3)
            assert np.isfinite(paths).all() and len(set(index.flat)) == len(paths)
            np.testing.assert_allclose(paths[index, 0, 0], 4500 * (1 + first), atol=1e-9, rtol=0)
            for i, day in enumerate(days):
                members = list(range(5*i, 5*i+5))
                seen = []
                for choice in range(5):
                    row = table[str(day), start, choice]
                    actions = paths[index[members, choice], 0, 0]
                    representative = all(not np.allclose(actions, prev, atol=1e-6, rtol=0) for prev in seen)
                    if representative:
                        seen.append(actions)
                    deltas = []
                    for m in members:
                        ref = paths[index[m, base[m]]]
                        alt = paths[index[m, choice]]
                        saving = (ref[:, 0].sum() - alt[:, 0].sum()) * .25
                        nh4 = 15 * (np.count_nonzero(alt[:, 1] > 4) - np.count_nonzero(ref[:, 1] > 4))
                        do = 15 * (np.count_nonzero(alt[:, 2] > 2) - np.count_nonzero(ref[:, 2] > 2))
                        deltas.append([ref[0, 0] - alt[0, 0], saving, nh4, do])
                    cut, saved, nh4, do = np.mean(deltas, axis=0)
                    np.testing.assert_allclose([cut, saved, nh4, do],
                        [float(row[k]) for k in ['first_cut_m3h', f'saved_{world}', f'nh4_min_{world}', f'do_min_{world}']],
                        atol=1e-8, rtol=0)
                    assert representative == (row['representative'] == 'True')
                    label = representative and cut > 1e-6 and saved >= 1 and nh4 <= 0 and do <= 0
                    assert label == (row[f'positive_{world}'] == 'True')
print('Verified 660 candidate rows in each model against five member trajectories.')
