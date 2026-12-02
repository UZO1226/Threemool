"""Aggregate paired contrasts across initializations and contiguous calendar blocks."""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from budget import CHECKS, CONDITIONS, HERE, MODES, OUT, SOURCE

ARMS = MODES[1:]
GROUPS = {'all': slice(None), 'original': slice(0, 16), 'new': slice(16, 32)}
NAMES = (*ARMS, 'prefix_full_minus_terminal_full', 'prefix_full_minus_prefix_head')
TARGETS = ('daily', 'local')


def correlations(scores, truth, nh, indices):
    n = len(indices)
    by_stage = []
    for j in range(1, 7):
        predictions = scores[indices, j]
        stacked = np.column_stack((predictions.reshape(n, -1), truth[indices, j], nh[indices, j]))
        ranks = rankdata(stacked, axis=0)
        ranks -= ranks.mean(0)
        control = ranks[:, -1:]
        residual = ranks[:, :-1] - control * ((control.T @ ranks[:, :-1]) / (control.T @ control))
        residual /= np.linalg.norm(residual, axis=0)
        by_stage.append((residual[:, :-2].T @ residual[:, -2:]).reshape(*predictions.shape[1:], 2))
    values = np.mean(by_stage, axis=0)
    assert np.isfinite(values).all()
    return np.concatenate((values, (values[:, 3]-values[:, 1])[:, None],
                           (values[:, 3]-values[:, 2])[:, None]), axis=1)


def read_scores(condition):
    rows = []
    for seed in range(32):
        arms = []
        for mode in ARMS:
            with np.load(OUT/f'seed{seed}/{mode}.npz') as z:
                np.testing.assert_array_equal(z['steps'], CHECKS)
                a = z[condition]
            arms.append(a[..., 0]-a[..., 1])
        rows.append(arms)
    return np.array(rows).transpose(2, 3, 4, 0, 1)


def main():
    rng = np.random.default_rng(1108)
    draws = {n: rng.integers(n, size=(10000, n)) for n in (16,32)}
    blocks = ((rng.integers(27, size=(399,7,1))+np.arange(4))%27).reshape(399,-1)[:,:27]
    seed_rows, rows = [], []
    for c in CONDITIONS:
        with np.load(SOURCE / f'{c}.npz') as z:
            truth = np.stack([z[k] for k in TARGETS], -1)
            nh = z['state'][..., 0]
        for step, scores in zip(CHECKS, read_scores(c)):
            a = correlations(scores, truth, nh, np.arange(135))
            date_means = {g: [] for g in GROUPS}
            if step == CHECKS[-1]:
                for block in blocks:
                    sample = correlations(scores, truth, nh, (5*block[:,None]+np.arange(5)).ravel())
                    for g, ix in GROUPS.items():
                        date_means[g].append(sample[ix].mean(0))
            for arm, name in enumerate(NAMES):
                for t, target in enumerate(TARGETS):
                    base = dict(step=step, condition=c, target=target, arm=name)
                    values = a[:,arm,t]
                    seed_rows.extend(dict(**base, seed=s, partial=w) for s,w in enumerate(values))
                    for group, ix in GROUPS.items():
                        w = values[ix]
                        lo, hi = np.quantile(w[draws[len(w)]].mean(1), [.025, .975])
                        day = [np.nan, np.nan]
                        if date_means[group]:
                            day = np.quantile(np.array(date_means[group])[:,arm,t], [.025,.975])
                        rows.append(dict(**base, group=group, mean=w.mean(), positive=int((w>0).sum()),
                                         seed_lo=lo, seed_hi=hi, day_lo=day[0], day_hi=day[1]))
    table = pd.DataFrame(rows)
    table.to_csv(HERE/'summary.csv', index=False)
    pd.DataFrame(seed_rows).to_csv(HERE/'seeds.csv', index=False)
    verdict = {}
    for g in GROUPS:
        selected = table.query('step==2880 and group==@g')
        full = selected.query("arm=='prefix_full'")
        later = full.query("condition!='held' and target=='daily'")
        n = 32 if g=='all' else 16
        signs = int(((full['mean']>0)&(full.positive>=3*n//4)).sum())
        above = int(((full['mean']>=.10)&(full.positive>=3*n//4)).sum())
        contrasts = [int((selected[selected.arm==k].seed_lo>0).sum()) for k in NAMES[-2:]]
        verdict[g] = dict(sign_cells=signs, threshold_cells=above, contrast_cells=contrasts,
                          direction=signs==6 and min(contrasts)>=5,
                          policy_candidate=bool(((later['mean']>=.10)&(later.day_lo>0)).all()))
    (HERE/'verdict.json').write_text(json.dumps(verdict, indent=2)+'\n')
    print(verdict, flush=True)


if __name__ == '__main__':
    main()
