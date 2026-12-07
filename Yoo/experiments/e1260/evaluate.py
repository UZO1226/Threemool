"""Fit cross-world, forward-in-time probes and score previously locked policies."""
import csv
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from simulate import dates, experiment, out, worlds

names = ('morning_learned', 'now_raw', 'now_frozen', 'now_learned')
days = np.array(dates()[0])
blocks = np.array_split(np.arange(len(days)), 5)


def metrics(trace):
    return np.stack([trace[:, :, 0].sum(1) * .25, (trace[:, :, 1] > 4).sum(1) * 15,
                     (trace[:, :, 2] > 2).sum(1) * 15], axis=1).reshape(-1, 5, 3)


def paths(world):
    with np.load(experiment.root / 'e1258' / f'{world}_A.npz') as base, np.load(out / f'{world}.npz') as new:
        for archive in (base, new):
            np.testing.assert_array_equal(days, archive['day'])
        return metrics(base['trace']), metrics(new['trace'])


def targets(base, high):
    return (high[:, :, 0] < base[:, :, 0]) & (high[:, :, 1:] <= base[:, :, 1:]).all(2)


def fit():
    result = dict(days=days, blocks=np.concatenate([np.full(len(b), i) for i, b in enumerate(blocks)]))
    for dest in worlds:
        src, = [world for world in worlds if world != dest]
        y = targets(*paths(src))
        with np.load(out / f'{src}.npz') as other, np.load(out / f'{dest}.npz') as current:
            for name in names:
                src_x = other[name].reshape(len(days), 5, -1)
                dst_x = current[name].reshape(len(days), 5, -1)
                scores = np.full(y.shape, np.nan)
                for val in blocks[1:]:
                    end = val[0]
                    assert days[end-1] < days[end]
                    labels = y[:end].ravel()
                    if np.unique(labels).size == 1:
                        scores[val] = labels[0]
                        continue
                    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))
                    model.fit(src_x[:end].reshape(-1, src_x.shape[2]), labels)
                    assert model[-1].n_iter_.max() < 2000
                    scores[val] = model.predict_proba(dst_x[val].reshape(-1, dst_x.shape[2]))[:, 1].reshape(-1, 5)
                assert np.isfinite(scores[blocks[1][0]:]).all()
                result[f'{dest}_{name}'] = scores
    with (out / 'locked.npz').open('xb') as stream:
        np.savez_compressed(stream, **result)


def write(name, rows):
    with (out / name).open('w') as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def score():
    auc_rows, outcomes, comparisons = [], [], []
    start = blocks[1][0]
    with np.load(out / 'locked.npz') as locked:
        for world in worlds:
            base, high = paths(world)
            y = targets(base, high)
            means = {}
            for name in (*names, 'A', 'always_switch'):
                if name in names:
                    prob = locked[f'{world}_{name}']
                else:
                    prob = np.full(y.shape, float(name == 'always_switch'))
                for index, val in enumerate(blocks[1:], start=1):
                    labels = y[val].ravel()
                    auc = roc_auc_score(labels, prob[val].ravel()) if np.unique(labels).size == 2 else np.nan
                    auc_rows.append(dict(world=world, method=name, block=index, first=days[val[0]], last=days[val[-1]],
                                         n_days=len(val), member_episodes=len(labels), positives=int(labels.sum()), auc=auc))
                use = prob[start:] >= .5
                daily = np.where(use[:, :, None], high[start:], base[start:]).mean(1)
                means[name] = daily.mean(0)
                air, nh, do = means[name]
                outcomes.append(dict(world=world, method=name, days=len(daily), switches=int(use.sum()),
                                     episodes=use.size, air=air, nh4_minutes=nh, do_minutes=do))
            for ref in ('A', 'morning_learned', 'now_raw', 'now_frozen', 'always_switch'):
                learned = means['now_learned']
                saved = 100 * (1 - learned[0] / means[ref][0])
                nh, do = learned[1:] - means[ref][1:]
                comparisons.append(dict(world=world, reference=ref, saved_pct=saved, delta_nh4_minutes=nh,
                                        delta_do_minutes=do, passed=bool(saved >= 1 and nh <= 0 and do <= 0)))
    write('blocks.csv', auc_rows)
    write('operations.csv', outcomes)
    write('comparisons.csv', comparisons)


if __name__ == '__main__':
    {'fit': fit, 'score': score}[sys.argv[1]]()
