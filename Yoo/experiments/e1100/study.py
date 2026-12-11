"""Blocked period classification and outcome-blind matching of DARROW mornings."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def assignments(distances, eligible):
    # One private dummy per row allows abstention. A missing match costs
    # more than the largest possible total distance among eligible pairs.
    n, m = distances.shape
    penalty = (n + 1) * (1 + distances[eligible].max(initial=0))
    costs = np.column_stack([np.where(eligible, distances, 2 * penalty), np.full((n, n), penalty)])
    rows, cols = linear_sum_assignment(costs)
    valid = cols < m
    return rows[valid], cols[valid]


def classify(raw, ordinal, left, right):
    indices = np.r_[left, right]
    y = np.r_[np.zeros(len(left), dtype=int), np.ones(len(right), dtype=int)]
    splits = [np.array_split(np.where(y == label)[0], 5) for label in (0, 1)]
    rows = []
    for fold, (part_a, part_b) in enumerate(zip(*splits), start=1):
        test = np.r_[part_a, part_b]
        delta = np.abs(ordinal[indices, None] - ordinal[indices[test]])
        train = delta.min(axis=1) > 1
        scaler = StandardScaler().fit(raw[indices[train]])
        xtr, xte = scaler.transform(raw[indices[train]]), scaler.transform(raw[indices[test]])
        logistic = LogisticRegression(C=1, class_weight='balanced', max_iter=2000).fit(xtr, y[train])
        neighbor = KNeighborsClassifier(n_neighbors=5).fit(xtr, y[train])
        for idx, probability, knn in zip(test, logistic.predict_proba(xte)[:, 1], neighbor.predict(xte)):
            rows.append(dict(index=int(indices[idx]), period_label=y[idx], fold=fold,
                             train_left=sum(train & (y==0)), train_right=sum(train & (y==1)),
                             probability=probability, logistic=int(probability > 0.5),
                             knn=knn, constant=int(y[train].mean() > .5)))
    return pd.DataFrame(rows)


def match(raw, ordinal, left, right, reference):
    sd = raw[reference].std(axis=0)
    active = sd > 1e-8
    x = raw[:, active] / sd[active]
    ref_dist = cdist(x[reference], x[reference])
    ref_dist[np.abs(ordinal[reference, None] - ordinal[reference]) < 2] = np.inf
    cutoff = np.quantile(ref_dist.min(axis=1), .9)
    distance = cdist(x[left], x[right])
    gap = np.abs(ordinal[left, None] - ordinal[right])
    eligible = (distance <= cutoff) & (gap >= 2)
    a, b = assignments(distance, eligible)
    return left[a], right[b], distance[a, b], cutoff, active.sum(), eligible.sum()


def study(source, output):
    output.mkdir(exist_ok=True, parents=True)
    with np.load(source) as data:
        raw = data['raw'].astype(float)
        days = data['days']
        ordinal = days.astype('datetime64[D]').astype(int)
        groups = np.repeat(np.arange(1, 6), [27, 27, 27, 27, 34])
        assert raw.shape == (142, 27) and np.all(np.diff(ordinal) > 0)
        folds, pairs, summaries = [], [], []
        for group, name in [(4, '4_to_5'), (1, '1_to_2')]:
            left = np.where(groups == group)[0]
            right = np.where(groups == group+1)[0]
            reference = np.where((groups != group) & (groups != group+1))[0]
            frame = classify(raw, ordinal, left, right)
            frame['day'] = days[frame['index']]
            frame['comparison'] = name
            folds.append(frame)
            a,b,distance,cutoff,ncol,nedge = match(raw, ordinal, left, right, reference)
            # Fetch the outcome field only after matching and classification.
            outcomes = data['outcomes']
            action = 0 if group==4 else 1
            target = outcomes[:, action, 1] - outcomes[:, action+1, 1]
            delta = target[b] - target[a]
            pairs.append(pd.DataFrame(dict(comparison=name, left=days[a], right=days[b],
                                           distance=distance, left_nh=target[a], right_nh=target[b], delta=delta)))
            result = dict(comparison=name, n_left=len(left), n_right=len(right), n_ref=len(reference),
                          active_columns=ncol, cutoff=cutoff, edges=nedge, pairs=len(a),
                          enough_pairs=bool(len(a)>=18), full_gap=target[right].mean()-target[left].mean(),
                          paired_gap=delta.mean() if len(a) else np.nan,
                          paired_median=np.median(delta) if len(a) else np.nan, n_positive=sum(delta>0))
            for model in ['constant','knn','logistic']:
                result[model+'_accuracy'] = (frame.period_label==frame[model]).mean()
                result[model+'_balanced'] = balanced_accuracy_score(frame.period_label, frame[model])
            result['distinguishable'] = min(result['logistic_accuracy'],result['logistic_balanced'])>.8
            summaries.append(result)
    pd.concat(folds,ignore_index=True).to_csv(output/'predictions.csv', index=False)
    pd.concat(pairs,ignore_index=True).to_csv(output/'pairs.csv', index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output/'summary.csv', index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=Path('/home/jio/fcsrl_src/results/e1098/daily.npz'))
    parser.add_argument('--output', type=Path, default=Path('/home/jio/fcsrl_src/results/e1100'))
    args = parser.parse_args()
    study(args.source, args.output)
