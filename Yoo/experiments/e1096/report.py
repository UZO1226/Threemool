"""Freeze the thresholds before evaluating development dates."""
import json
import sys

import numpy as np
import pandas as pd

from sweep import HERE, NAMES, OUT, SPLITS, THRESHOLDS, T, evaluation

METRICS = list(T.rules.COLS)
SELECTION = OUT / 'selection.json'


def daily(split, members):
    draws = []
    for draw in evaluation.DRAWS:
        with np.load(OUT / f'{split}_{draw}.npz') as z:
            assert z['draw'] == draw and list(z['names']) == NAMES
            m = z['metrics']
            relative = T.rules.relative(m, m[-1])
            n = len(z['day']) // 5
            np.testing.assert_array_equal(z['member'].reshape(n, 5), np.tile(np.arange(5), (n, 1)))
            days = z['day'].reshape(n, 5)
            assert (days == days[:, :1]).all() and len(set(days[:, 0])) == n
            draws.append(relative.reshape(len(NAMES), n, 5, 4)[:, :, members, :].mean(2))
    return np.mean(draws, axis=0)


def select(days):
    ok = T.rules.physical(days[:len(THRESHOLDS)].mean(1))
    return float(THRESHOLDS[ok][-1]) if ok.any() else None


def freeze():
    choices = {'train': select(daily('train', [0, 1, 2, 3])),
               'held': select(daily('held', range(5)))}
    if SELECTION.exists():
        assert json.loads(SELECTION.read_text()) == choices
    else:
        with SELECTION.open('x') as f:
            json.dump(choices, f, indent=2)
            f.write('\n')
    print('frozen thresholds', choices)


def summarize():
    choices = json.loads(SELECTION.read_text())
    rows, selected = [], []
    for label, split, members in [('train', 'train', range(4)), ('member4', 'train', [4]),
                                  *[(s, s, range(5)) for s in SPLITS[1:]]]:
        values = daily(split, members)
        means = values.mean(1)
        n = values.shape[1]
        rng = np.random.default_rng(1096)
        starts = rng.integers(n, size=(5000, (n+3)//4, 1))
        blocks = ((starts + np.arange(4)) % n).reshape(5000, -1)[:, :n]
        for i, name in enumerate(NAMES):
            row = dict(split=label, policy=name, passed=bool(T.rules.physical(means[i])),
                       **dict(zip(METRICS, means[i])))
            rows.append(row)
            for source, theta in choices.items():
                if theta is None or name != f't{theta:.1f}':
                    continue
                change = values[i] - values[0]
                lo, hi = np.quantile(change[blocks].mean(1), [.025, .975], axis=0)
                for metric, avg, low, high in zip(METRICS, change.mean(0), lo, hi):
                    selected.append(dict(split=label, source=source, theta=theta, metric=metric,
                                         mean=avg, lo=low, hi=high))
    table = pd.DataFrame(rows).set_index(['split', 'policy'])
    table.to_csv(HERE / 'grid.csv')
    pd.DataFrame(selected, columns=['split','source','theta','metric','mean','lo','hi']).to_csv(
        HERE / 'paired.csv', index=False)
    theta = choices['train']
    monotone, passes, savings, water, nh_fail = [], [], [], [], []
    for label in ('dev_raw', 'dev_refit'):
        curve = table.loc[label].loc[NAMES[:len(THRESHOLDS)], 'nh'].to_numpy()
        monotone.append(bool((np.diff(curve) > -1e-8).all()))
        if theta is not None:
            candidate = table.loc[label, f't{theta:.1f}']
            diff = candidate[METRICS].astype(float) - table.loc[(label, 't0.3'), METRICS].astype(float)
            passes.append(bool(candidate.passed))
            savings.append(bool(diff['save_pct'] >= .25))
            water.append(bool((diff[METRICS[1:]] <= 0).all()))
            nh_fail.append(bool(candidate.nh > .05))
    if not all(monotone):
        outcome = '개발 NH4의 단조 가설 보류'
    elif theta is None:
        outcome = '학습 기준을 충족한 후보 없음'
    elif theta == .3:
        outcome = '학습 기준 내 문턱 확대 없음'
    elif all(passes) and all(savings):
        outcome = '운전 한도 내 추가 절감'
    elif any(nh_fail):
        outcome = '학습에서 선택한 문턱의 NH4 한도 전이 실패'
    else:
        outcome = '사전 판정 미결'
    verdict = dict(selected=choices, monotone=monotone, outcome=outcome,
                   simultaneous=bool(theta is not None and all(water) and all(savings)))
    (HERE / 'verdict.json').write_text(json.dumps(verdict, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(verdict, ensure_ascii=False))


if __name__ == '__main__':
    if sys.argv[1] == 'select':
        freeze()
    elif sys.argv[1] == 'summarize':
        summarize()
    else:
        raise ValueError(sys.argv[1])
