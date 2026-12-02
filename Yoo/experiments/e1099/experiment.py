"""Nested date-block calibration on archived DARROW counterfactual rollouts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

METRICS = ['save_pct', 'nh', 'nh_min', 'do_min']
LIMIT = 0.05
FIXED = {'neutral': 2, '002': 1, 'broad': 0}


def predict(features, train, test, targets):
    by_seed = []
    for x in features:
        scaler = StandardScaler().fit(x[train])
        model = Ridge(alpha=10).fit(scaler.transform(x[train]), targets[train])
        by_seed.append(model.predict(scaler.transform(x[test])))
    return np.stack(by_seed)


def actions(rule, cutoff, scores):
    if rule in FIXED:
        return np.full(len(scores), FIXED[rule])
    return np.select([scores[:, 0] <= cutoff, scores[:, 1] <= cutoff], [0, 1], default=2)


def calibrate(scores, outcomes, blocks, adaptive, per_block):
    rules = [(key, np.nan) for key in FIXED]
    if adaptive:
        rules.extend(('score', cutoff) for cutoff in np.r_[-np.inf, np.unique(scores), np.inf])
    seen, feasible = set(), []
    for order, (rule, cutoff) in enumerate(rules):
        act = actions(rule, cutoff, scores)
        if act.tobytes() in seen:
            continue
        seen.add(act.tobytes())
        realized = outcomes[np.arange(len(act)), act]
        mean = realized.mean(0)
        worst = max(realized[blocks == g, 1].mean() for g in np.unique(blocks))
        if (worst if per_block else mean[1]) <= LIMIT:
            feasible.append((-mean[0], mean[1], order, rule, cutoff, worst, bool((act != 2).any())))
    saving, nh, _, rule, cutoff, worst, _ = min(feasible)
    return dict(rule=rule, cutoff=cutoff, inner_save=-saving, inner_nh=nh, worst_nh=worst,
                n_feasible=len(feasible), n_non_neutral=sum(x[-1] for x in feasible))


def run(inputs, output, summary):
    output.mkdir(parents=True, exist_ok=True)
    with np.load(inputs) as z:
        days, outcomes, refit = (z[k] for k in ('days', 'outcomes', 'refit'))
        raw = z['raw']
        features = dict(constant=None, raw=raw[None], gaussian=np.stack([
            raw @ (np.random.default_rng(s).normal(size=(27, 129)) / np.sqrt(27)) for s in range(16)
        ]), frozen=z['frozen'], full=z['full'])
    blocks = np.repeat(np.arange(1, 6), [27, 27, 27, 27, 34])
    targets = outcomes[:, :2, 1]
    assert len(set(days)) == len(blocks) and np.all(days[:-1] < days[1:])
    choices, inner, calibration = [], [], []
    rep, predictions = [], {}
    for model, x in features.items():
        cache = {}

        def scores(train, test):
            if x is None:
                return np.zeros((1, sum(test), 2))
            key = (train.tobytes(), test.tobytes())
            if key not in cache:
                cache[key] = predict(x, train, test, targets)
            return cache[key]

        for g in range(1, 6):
            train = blocks != g
            oof = np.full((len(days), 2), np.nan)
            for j in np.unique(blocks[train]):
                oof[blocks == j] = scores(train & (blocks != j), blocks == j).mean(0)
            external = scores(train, ~train).mean(0)
            for day, b, (broad, base) in zip(days[train], blocks[train], oof[train]):
                inner.append((model, g, day, b, broad, base))
            for scheme in ['pooled', 'all_blocks']:
                selected = calibrate(oof[train], outcomes[train], blocks[train], x is not None, scheme == 'all_blocks')
                calibration.append(dict(model=model, block=g, scheme=scheme, **selected))
                act = actions(selected['rule'], selected['cutoff'], external)
                worlds = {'raw': outcomes[~train]}
                if g == 5:
                    worlds['refit'] = refit
                for world, values in worlds.items():
                    for day, score, a, obs in zip(days[~train], external, act, values):
                        choices.append((model, g, scheme, world, day, *score, a, *obs[a], *(obs[a]-obs[1])))
        if x is not None:
            pred = scores(blocks <= 3, blocks > 3)
            predictions[model] = pred
            for period, mask in [('last61', blocks[81:] > 3), ('block4', blocks[81:] == 4), ('block5', blocks[81:] == 5)]:
                for s, pred_seed in enumerate(pred):
                    for a, name in enumerate(['broad', '002']):
                        y, p = targets[81:, a][mask], pred_seed[mask, a]
                        rep.append((model, period, s, name, spearmanr(y, p).statistic, r2_score(y, p), p.mean(), y.mean()))
    pd.DataFrame(inner, columns=['model','block','day','inner_block','broad','base']).to_csv(output/'inner_scores.csv', index=False)
    pd.DataFrame(calibration).to_csv(output/'calibration.csv', index=False)
    delta = ['diff_'+m for m in METRICS]
    df = pd.DataFrame(choices, columns=['model','block','scheme','world','day','broad','base','action',*METRICS,*delta])
    df.to_csv(output/'daily_choices.csv', index=False)
    folds = df.groupby(['model','scheme','world','block'])[METRICS+delta].mean().reset_index()
    folds['strong'] = (folds.diff_save_pct >= .25) & (folds[delta[1:]] <= 0).all(axis=1)
    folds.to_csv(summary/'folds.csv', index=False)
    table = []
    for sc, frame in df.query("world=='raw'").groupby('scheme'):
        const = frame[frame.model=='constant'].save_pct.mean()
        for m, d in frame.groupby('model'):
            f = folds.query("world=='raw' and scheme==@sc and model==@m")
            n = int((f.nh<=LIMIT).sum())
            extra = d.save_pct.mean()-const
            table.append(dict(scheme=sc, model=m, n_pass=n, extra_vs_const=extra, n_strong=int(f.strong.sum()),
                              broad=int((d.action==0).sum()), base=int((d.action==1).sum()), neutral=int((d.action==2).sum()),
                              **d[METRICS+delta].mean().to_dict(), operation_pass=bool(n==5 and extra>=.25 and (d.action!=2).any())))
    table = pd.DataFrame(table)
    table.to_csv(summary/'summary.csv', index=False)
    rep = pd.DataFrame(rep, columns=['model','period','seed','target','rho','r2','mean_pred','mean_target'])
    rep.to_csv(output/'representation.csv', index=False)
    np.savez_compressed(output/'future_predictions.npz', days=days[81:], truth=targets[81:], **predictions)
    draws = np.random.default_rng(1099).integers(16, size=(10000, 16))
    stats = []
    for (period,target), sub in rep.groupby(['period','target']):
        for metric in ['rho','r2']:
            by_seed = sub.pivot(index='seed', columns='model', values=metric)
            diff = (by_seed.full-by_seed.frozen).to_numpy()
            lo, hi = np.quantile(diff[draws].mean(1), [.025,.975])
            stats.append(dict(period=period,target=target,metric=metric,**by_seed.mean().to_dict(),diff=diff.mean(),lo=lo,hi=hi))
    stats = pd.DataFrame(stats)
    stats.to_csv(summary/'paired.csv',index=False)
    verdict = dict(operational=table.query("scheme=='all_blocks' and operation_pass").model.tolist(),
                   representation=bool((stats.query("period=='last61'").lo>0).all()))
    (summary/'verdict.json').write_text(json.dumps(verdict, indent=2)+'\n')
    print(table.to_string(index=False), stats.query("period=='last61'").to_string(index=False), verdict, sep='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--summary', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.summary.mkdir(exist_ok=True, parents=True)
    run(args.inputs, args.output, args.summary)
