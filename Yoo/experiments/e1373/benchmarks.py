"""Compare the frozen forecasts against three concentration-only benchmarks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
SLOTS = np.arange(4, 92)
TARGETS = ('DO3', 'NH4')
METHODS = ('K', 'P', 'C', 'T', 'J')


def forecasts(history, today):
    """Inputs contain one target, with time on the final axis."""
    t = SLOTS
    now = history[:, t]
    past_change = now - history[:, t-4]
    ahead = history[:, t+4] - now
    x = np.stack((now, past_change), axis=-1)
    xbar = x.mean(axis=0)
    ybar = ahead.mean(axis=0)
    slopes = np.linalg.lstsq((x-xbar).reshape(-1, 2), (ahead-ybar).ravel(), rcond=None)[0]
    base = today[:, t]
    trend = base - today[:, t-4]
    centered = np.stack((base, trend), axis=-1) - xbar
    return np.maximum(0, np.stack((base+ybar, base+trend, base+ybar+centered@slopes)))


def smoke():
    history = 1 + np.arange(68)[:, None] + 2*np.arange(96)
    today = history[:2] + 3
    prediction = forecasts(history, today)
    np.testing.assert_allclose(prediction, np.broadcast_to(today[:, SLOTS+4], prediction.shape))
    changed = today.copy()
    changed[:, 46:] += 100
    np.testing.assert_equal(forecasts(history, changed)[:, :, SLOTS <= 45], prediction[:, :, SLOTS <= 45])


def run(out):
    prior = np.sort(np.load(ROOT/'e1260/locked.npz')['days'])
    frozen = np.load(ROOT/'e1372/origins.npz')
    dates = frozen['dates']
    np.testing.assert_equal(prior[68:], dates)
    np.testing.assert_equal(frozen['t'], SLOTS)
    np.testing.assert_equal(frozen['methods'], ['F', 'H', 'K', 'P'])
    np.testing.assert_equal(frozen['targets'], TARGETS)
    table = pd.read_pickle(ROOT/'e139/main/prefix148/prepared/data.pkl')['data']
    data = np.stack([table.loc[d, ['do3', 'nh4']].to_numpy() for d in prior])
    assert data.shape == (113, 96, 2) and np.isfinite(data).all()
    truth = data[68:, SLOTS+4]
    np.testing.assert_equal(truth, frozen['truth'])
    np.testing.assert_equal(data[68:, SLOTS], frozen['pred'][3])
    pred = np.empty((5, *truth.shape))
    pred[:2] = frozen['pred'][[2, 3]]
    for day in range(0, len(dates), 2):
        for j in range(2):
            pred[2:, day:day+2, :, j] = forecasts(data[day:day+68, :, j], data[day+68:day+70, :, j])
    daily = abs(pred-truth).mean(axis=2)
    starts = np.random.default_rng(0).integers(45, size=(3000, 15))
    picks = ((starts[:, :, None] + np.arange(3)) % 45).reshape(-1, 45)
    rows = []
    for index, method in enumerate(METHODS):
        for j, target in enumerate(TARGETS):
            diff = daily[0, :, j] - daily[index, :, j]
            lo, hi = np.quantile(diff[picks].mean(axis=1), [.025, .975])
            rows.append((target, method, daily[index, :, j].mean(), diff.mean(), lo, hi,
                         int((diff < 0).sum()), diff[:22].mean(), diff[22:].mean()))
    report = pd.DataFrame(rows, columns=('target','method','mae','K_minus_method','lo','hi','K_win_days','first22','last23'))
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'predictions.npz', dates=dates, slots=SLOTS, methods=METHODS,
                        targets=TARGETS, truth=truth, pred=pred)
    report.to_csv(out/'comparison.csv', index=False)
    print(report.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT/'e1373')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    smoke() if args.smoke else run(args.out)
