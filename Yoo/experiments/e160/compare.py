"""Rebuild the frozen e159 decisions. Inspect paired disagreements and severity."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e159'))
import pilot as p

ARMS = ('original', 'updated')
METRICS = ('air', 'nh4_count', 'do_count', 'nh4_excess')


def pairs_of(keys):
    groups = []
    for member in np.unique(keys[:, 2]):
        ids = np.flatnonzero(keys[:, 2] == member)
        ids = ids[np.lexsort((keys[ids, 1], keys[ids, 0]))]
        groups.append(ids[:len(ids)//2*2].reshape(-1, 2))
    return np.concatenate(groups)


def threshold_floor(score, ref):
    # Include rejecting all and accepting all. Move tied values together.
    grid = np.r_[-np.inf, np.unique(score)]
    mismatches = ((score[:, None] <= grid) != ref[:, None]).sum(axis=0)
    return mismatches.min()


def category(change):
    nh, do, integral = change[:,1:].T
    out = np.full(len(nh), 'clean', dtype=object)
    out[integral > p.TOL] = 'excess_only_small'
    out[integral >= .1] = 'excess_only_large'
    out[nh > p.TOL] = 'nh4_count'
    out[do > p.TOL] = 'do_count'
    out[(nh > p.TOL) & (do > p.TOL)] = 'both_counts'
    return out


def reconstruct(seed, ds, rows, reference):
    root = p.ROOT
    agent = p.old.E.restore(seed)
    with np.load(root/f'e88/main/probe{seed}.npz') as z:
        keys, val = z['train_keys'], z['keys']
        train_quality = (z['train_totals'][:,1] - z['train_totals'][:,0])[:,1:]
        delta, dates = z['change'], z['dates']
        np.testing.assert_array_equal(dates, np.asarray(ds[140:], str))
    inputs = []
    for path, days, part, idx in [
        (root/f'e88/main/{seed}_early_down.npz', ds[:140], rows[:140], keys),
        (p.old.probe.SOURCE/f'{seed}_train48_down.npz', ds[140:], rows[140:], val)]:
        archive, check = p.old.read_candidates(path, days)
        np.testing.assert_array_equal(check, idx)
        inputs.append(p.old.before_action(part, archive, idx))
    learned = p.fit('updated', agent, seed, *[p.tensors(agent, *i) for i in inputs],
                    train_quality, p.old.weights(keys[:,0]), 200)
    orig = [p.old.probe.head(agent, x, q-p.old.R.STEP) - p.old.probe.head(agent, x, q)
            for x, q in inputs]
    pairs = pairs_of(val)
    first = pairs[:,0]
    selected, scores = {}, {}
    ref_keep = np.zeros(len(val), bool)
    ref_keep[pairs.ravel()] = True
    with np.load(root/f'e159/main/scores{seed}.npz') as archive:
        for arm, (tr, vs) in zip(ARMS, (orig, learned)):
            np.testing.assert_array_equal(vs, archive[arm])
            limit = np.median(tr)
            keep, take = p.old.paired_decisions(val, -vs, -limit)
            np.testing.assert_array_equal(keep, ref_keep)
            pick = np.where(vs[first] <= limit, first, pairs[:,1])
            np.testing.assert_array_equal(np.flatnonzero(take), np.sort(pick))
            selected[arm] = pick
            scores[arm] = vs[first]
            saved = p.evaluate(seed, arm, tr, vs, val, delta)
            for key in ['cuts', 'harmed', *METRICS]:
                np.testing.assert_allclose(saved[key], reference.loc[(seed,arm),key], atol=1e-10, rtol=0)
    original, updated = [selected[arm] for arm in ARMS]
    changed = updated != original
    tags = category(delta)
    pairs_out = pd.DataFrame(dict(seed=seed, pair=np.arange(len(first)), changed=changed))
    for arm in ARMS:
        pick = selected[arm]
        pairs_out[arm] = tags[pick]
        for i, key in enumerate(METRICS):
            pairs_out[f'{arm}_{key}'] = delta[pick,i]
        pairs_out[f'{arm}_date'] = dates[val[pick,0]]
    choice = np.zeros(len(val))
    choice[updated] += 1
    choice[original] -= 1
    excess = delta[keep,3]
    sign = choice[keep]
    impact = pd.DataFrame(dict(date=dates[val[keep,0]], net=sign*excess,
                               positive=sign*np.maximum(0,excess), negative=sign*np.minimum(0,excess)))
    day = impact.groupby('date').mean().reset_index()
    day['seed'] = seed
    expected = reference.loc[(seed,'updated'),'nh4_excess'] - reference.loc[(seed,'original'),'nh4_excess']
    np.testing.assert_allclose(day.net.mean(), expected, atol=1e-10)
    np.testing.assert_allclose(day.positive + day.negative, day.net, atol=1e-10)
    floor = threshold_floor(scores['updated'], original == first)
    assert floor <= changed.sum()
    return pairs_out, day, dict(seed=seed, pairs=len(first), disagreements=changed.sum(),
            minimum_with_threshold=floor, first_original=(original==first).sum(),
            first_updated=(updated==first).sum(), rank_corr=spearmanr(scores['original'],scores['updated']).statistic)


def run(out):
    ds, rows = p.old.E.load_train()
    ref = pd.read_csv(HERE.parent/'e159/metrics.csv').set_index(['seed','method'])
    pairs, days, thresholds = zip(*(reconstruct(s, ds, rows, ref) for s in range(5)))
    pairs, days = pd.concat(pairs), pd.concat(days)
    assert len(pairs) == 709
    out.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(out/'pairs.csv', index=False)
    changed = pairs[pairs.changed]
    pd.crosstab(changed.original, changed.updated).to_csv(HERE/'category_pairs.csv')
    rows = []
    for seed, g in pairs.groupby('seed'):
        d = g[g.changed]
        old, new = d.original != 'clean', d.updated != 'clean'
        row = dict(thresholds[seed], common_harmed=((~g.changed) & (g.original != 'clean')).sum(),
                   old_only=(old & ~new).sum(), new_only=(~old & new).sum(),
                   both=(old & new).sum(), neither=(~old & ~new).sum())
        for arm in ARMS:
            for metric in METRICS[1:]:
                row[f'{arm}_{metric}_events'] = (d[f'{arm}_{metric}'] > p.TOL).sum()
        rows.append(row)
    pd.DataFrame(rows).to_csv(HERE/'decisions.csv', index=False)
    seed_avg = days.groupby('seed')[['net','positive','negative']].mean()
    seed_avg['without_seed'] = [(seed_avg.net.sum()-v)/(len(seed_avg)-1) for v in seed_avg.net]
    seed_avg.to_csv(HERE/'severity_seeds.csv')
    # Per-date contribution to the original mean. Deletion recomputes seed denominators.
    days['contribution'] = days.net / days.groupby('seed').net.transform('count') / len(seed_avg)
    totals = days.groupby('date').contribution.sum().to_frame()
    totals['without_date'] = [days[days.date != day].groupby('seed').net.mean().mean() for day in totals.index]
    np.testing.assert_allclose(totals.contribution.sum(), seed_avg.net.mean(), atol=1e-10)
    totals.to_csv(HERE/'severity_dates.csv')
    top = totals.contribution.abs().nlargest(3).index
    rest = days[~days.date.isin(top)].groupby('seed').net.mean()
    summary = dict(top_absolute_dates=list(top), mean_after_removing_three=float(rest.mean()))
    for arm in ARMS:
        summary[arm + '_all'] = {k:int(v) for k,v in pairs[arm].value_counts().items()}
        assert summary[arm + '_all']['clean'] == 709 - int(ref.xs(arm, level='method').harmed.sum())
    (HERE/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=p.ROOT/'e160/main')
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.out)
