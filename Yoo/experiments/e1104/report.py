"""Matched comparisons with separate uncertainty over model fits and dates."""
import json
import numpy as np
import pandas as pd

from replay import ARMS, DRAW, HERE, OUT, ROOT, SEEDS, SELECT, T, archive

COLS = ('save_pp', 'nh', 'nh_min', 'do_min')
GROUPS = [(4, slice(0, 27)), (5, slice(27, 54))]


def joint(v):
    return (v[..., 0] >= .25) & (v[..., 1:] <= 0).all(axis=-1)


def read_fits(variant):
    policies, rules = [], []
    for fit in SEEDS:
        name = f'{variant}_{fit}.npz'
        with np.load(ROOT/'e1103'/name) as base, np.load(OUT/name) as z:
            np.testing.assert_array_equal(base['day'], z['day'])
            np.testing.assert_array_equal(z['policy_seed'], np.arange(16))
            np.testing.assert_array_equal(z['arm'], ARMS)
            np.testing.assert_array_equal(z['member'], np.arange(5))
            assert base['sha256'] == z['sha256'] and z['draw'] == DRAW
            (k,) = np.flatnonzero(base['draw'] == DRAW)
            codes = list(base['codes'])
            neutral = base['metrics'][k, codes.index('111')]
            control = base['metrics'][k, codes.index('002')]
            policies.append(T.rules.relative(z['metrics'], neutral).mean(-2))
            rules.append(T.rules.relative(control, neutral).mean(-2))
    return np.stack(policies), np.stack(rules)


def intervals(daily, fits, days):
    # Retain all policy seeds. Resample only one axis of variation at a time.
    mean_seed = daily.mean(axis=1)
    by_fit = mean_seed.mean(axis=1)
    by_day = mean_seed.mean(axis=0)
    result = {}
    for j, col in enumerate(COLS):
        f = np.quantile(by_fit[fits, j].mean(1), [.025, .975])
        d = np.quantile(by_day[days, j].mean(1), [.025, .975])
        for name, value in zip(('mean', 'fit_lo', 'fit_hi', 'day_lo', 'day_hi'),
                               (by_day[:, j].mean(), *f, *d)):
            result[f'{col}_{name}'] = value
    return result


def draw_sensitivity():
    rows = []
    for fit, split, sel, sl in [(0, 'held', np.arange(27), slice(0,27)),
                                (0, 'dev_raw', SELECT, slice(27,54)),
                                (198, 'dev_refit', SELECT, slice(27,54))]:
        with np.load(ROOT/f'e1103/A_{fit}.npz') as z:
            target = z['metrics'][:, list(z['codes']).index('002'), sl, :, 1]
            days = z['day'][sl]
        for arm in ARMS:
            samples = []
            for s in range(16):
                past, labels = archive(arm, s, split, sel)
                np.testing.assert_array_equal(labels, days)
                samples.append((past[..., 1] - target).mean((1, 2)))
            draws = np.mean(samples, axis=0)
            rows.append(dict(fit=fit, condition=split, arm=arm, one=draws[0],
                             eight=draws.mean(), positive_draws=(draws>0).sum()))
    pd.DataFrame(rows).to_csv(HERE/'draw_sensitivity.csv', index=False)


def main():
    fit_rows, group_rows, pair_rows = [], [], []
    rng = np.random.default_rng(1104)
    fit_idx = rng.integers(8, size=(10000, 8))
    day_idx = {g: ((rng.integers(27, size=(10000,7,1))+np.arange(4))%27).reshape(10000,-1)[:, :27]
               for g, _ in GROUPS}
    for variant in ('A', 'B'):
        policies, rules = read_fits(variant)
        for g, sl in GROUPS:
            exposure = 'included' if (variant == 'A') == (g == 4) else 'excluded'
            world = dict(group=g, variant=variant, exposure=exposure)
            vs_rule = policies[:, :, :, sl] - rules[:, None, None, sl]
            vs_frozen = policies[:, 0, :, sl] - policies[:, 1, :, sl]
            for arm, daily in [*zip(ARMS, vs_rule.transpose(1,0,2,3,4)), ('full-frozen', vs_frozen)]:
                m = daily.mean(axis=2)
                row = dict(**world, arm=arm, positive_fits=int((m.mean(1)[:,1] > 0).sum()),
                           **intervals(daily, fit_idx, day_idx[g]))
                group_rows.append(row)
                for k, s in enumerate(SEEDS):
                    observed = policies[k, ARMS.index(arm) if arm in ARMS else 0, :, sl].mean(axis=1)
                    fit_rows.append(dict(**world, arm=arm, fit_seed=s,
                                         policy_seeds_positive_nh=int((m[k,:,1]>0).sum()),
                                         joint_full_vs_frozen=int(joint(m[k]).sum()) if arm=='full-frozen' else None,
                                         physical_passes=int(T.rules.physical(observed).sum()) if arm in ARMS else None,
                                         **dict(zip(COLS,m[k].mean(0)))))
            for s, metrics in enumerate(vs_frozen.mean((0,2))):
                pair_rows.append(dict(**world, seed=s, joint=bool(joint(metrics)), **dict(zip(COLS, metrics))))
    summary, pairs = pd.DataFrame(group_rows), pd.DataFrame(pair_rows)
    summary.to_csv(HERE/'comparisons.csv', index=False)
    pairs.to_csv(HERE/'paired_seeds.csv', index=False)
    pd.DataFrame(fit_rows).to_csv(HERE/'by_fit.csv', index=False)
    selected = summary.query("exposure=='excluded' and arm!='full-frozen'")
    primary = selected.pivot(index='arm', columns='group', values='positive_fits')
    passed = pairs.query("exposure=='excluded'").pivot(index='seed', columns='group', values='joint')
    verdict = dict(nh_above_rule={a:[int(x) for x in primary.loc[a]] for a in ARMS},
                   rank_supported=bool((primary>=7).all().all()), joint_counts=passed.sum().tolist(),
                   same_seed_both=int(passed.all(axis=1).sum()), joint_supported=bool((passed.sum()>=12).all()))
    (HERE/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    draw_sensitivity()
    print(verdict,flush=True)


if __name__ == '__main__':
    main()
