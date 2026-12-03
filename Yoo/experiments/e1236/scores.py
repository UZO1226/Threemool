"""Compare each trio to its own solo members and to the original four."""
from itertools import product
from runpy import run_path
import numpy as np
import pandas as pd
from omit import GROUPS, HERE, OUT, old, allowed_days, native
daily = run_path(str(HERE.parent / 'e1218' / 'report.py'))['daily']


def main():
    episodes = list(product(allowed_days(), range(5)))
    rows = []
    for world in old.WORLDS:
        for group, seeds in GROUPS.items():
            with np.load(old.root / f'e1218/{world}_{group}_full.npz') as parent:
                assert list(zip(parent['day'], parent['member'])) == episodes
                np.testing.assert_equal(seeds, parent['seeds'])
                four = daily(parent['values'])
            solos = {s: daily(native('full', s, world, episodes)) for s in seeds}
            for omitted in seeds:
                kept = [s for s in seeds if s != omitted]
                with np.load(OUT / f'{world}_omit{omitted}.npz') as trio:
                    np.testing.assert_equal(kept, trio['seeds'])
                    assert list(zip(trio['day'], trio['member'])) == episodes
                    three = daily(trio['values'])
                solo = np.mean([solos[s] for s in kept], axis=0)
                for period, section in [('all', slice(None)), ('early', slice(16)), ('late', slice(16, None))]:
                    a, b, c = [x[section].mean(0) for x in (three, solo, four)]
                    pct = 100 * (a[0] / b[0] - 1)
                    passed = (a <= b * [.99, 1, 1]).all()
                    rows.append([world, group, omitted, period, *a, *b, *c, pct, *(a-b)[1:], *(a-c), passed])
    cols = ['world', 'group', 'omitted', 'period']
    cols += [f'{arm}_{key}' for arm in ('trio','solo','four') for key in ('air','nh','do')]
    cols += 'air_pct nh_delta do_delta parent_air_delta parent_nh_delta parent_do_delta passed'.split()
    frame = pd.DataFrame(rows, columns=cols)
    frame.to_csv(HERE / 'scores.csv', index=False)
    print(frame.pivot(index=['period','omitted'], columns='world', values='passed').to_string())


if __name__ == '__main__':
    main()
