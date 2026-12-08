"""Test hiding the current DO3 concentration from its fitted increment."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

ROOT = Path('/home/jio/fcsrl_src/results')
ERRORS = ('max_mae', 'do3_mae', 'nh4_mae')
OUTCOMES = ('volume', 'terminal_nh4', 'nh4_minutes', 'do_minutes')
ARMS = ('N', 'M', 'H')


def features(state, exo, flow, previous):
    return np.concatenate((state, exo, flow / 1000, previous / 1000), axis=-1)


def hide_level(x):
    x = x.copy()
    x[..., 4] = 0
    return x


def corrected_step(current, change, upper):
    raw = current + change
    return raw.clip(0, upper), (raw < 0) | (raw > upper)


def smoke():
    x = np.arange(48.).reshape(2, 24)
    shifted = x.copy()
    shifted[:, 4] += 0.25
    np.testing.assert_equal(hide_level(x), hide_level(shifted))
    np.testing.assert_equal(hide_level(x)[:, 5:], x[:, 5:])
    delta = hide_level(x)[:, 0] / 100
    raw, _ = corrected_step(x[:, 4], delta, 100)
    moved, _ = corrected_step(shifted[:, 4], delta, 100)
    np.testing.assert_equal(moved - raw, [0.25, 0.25])
    bounded, clipped = corrected_step(np.array([1., 1.]), [-2., 3.], 2.)
    np.testing.assert_equal(bounded, [0., 2.])
    assert clipped.all()


def rollout(initial, previous, exo, air, bank, upper, model, arm):
    state = initial
    path, clips = [], []
    for h in range(air.shape[1]):
        x = features(state, exo[:, h], air[:, h], previous)
        delta = np.column_stack([reg.predict(x) for reg in bank[:4]])
        if arm == 'H':
            last = np.zeros(len(x))
        else:
            last = model.predict(hide_level(x) if arm == 'M' else x)
        state, clipped = corrected_step(state, np.column_stack((delta, last)), upper)
        path.append(state)
        clips.append(clipped[:, 4])
        previous = air[:, h]
    return np.stack(path, axis=1), np.stack(clips, axis=1)


def daily_rows(fold, dates, arm, p, obs, air=None):
    mx = p[..., 2:].max(-1)
    true = obs[..., 2:].max(-1)
    nh = p[..., 0]
    exceeded, actual = mx > 2, true > 2
    rows = []
    for day in np.unique(dates):
        i = dates == day
        errors = [abs(mx[i]-true[i]).mean(), abs(p[i, :, 4]-obs[i, :, 4]).mean(),
                  abs(nh[i]-obs[i, :, 0]).mean()]
        events = [(exceeded[i] & actual[i]).sum(), (exceeded[i] & ~actual[i]).sum(),
                  (~exceeded[i] & actual[i]).sum()]
        outcomes = [np.nan]*4 if air is None else [
            air[i].sum((1, 2)).mean()/4, nh[i, -1].mean(),
            (nh[i]>4).sum(1).mean()*15, exceeded[i].sum(1).mean()*15]
        if arm.startswith('F'):
            errors, events = [np.nan]*3, [np.nan]*3
        rows.append((fold, day, arm, *errors, *outcomes, *events))
    return rows


def run(out):
    out.mkdir(exist_ok=False)
    z = np.load(ROOT/'e1287/inputs.npz')
    order = z['days'].argsort()
    days, state, exo, flow = [z[k][order] for k in ('days','state','exo','zone')]
    rows = []
    for fold in range(3):
        start = 18 + 9*fold
        train = slice(1, start-2)
        ref = np.load(ROOT/f'e1347/fold{fold}.npz')
        np.testing.assert_equal(days[train], ref['train'])
        bank, upper = joblib.load(ROOT/f'e1322/models{fold}.joblib')
        bank = bank[1]
        prior = np.concatenate((flow[train, :1], flow[train, :-2]), axis=1)
        x = features(state[train, :-1], exo[train, :-1], flow[train, :-1], prior).reshape(-1, 24)
        y = np.diff(state[train, :, 4], axis=1).ravel()
        full = clone(bank[4]).fit(x, y)
        masked = clone(bank[4]).fit(hide_level(x), y)
        np.testing.assert_array_equal(full.predict(x), bank[4].predict(x))
        joblib.dump(masked, out/f'model{fold}.joblib')
        dates, u = ref['dates'], ref['u']
        d = days.searchsorted(dates)
        t = u[:, None] + np.arange(1, 9)
        obs = state[d[:, None], t+1]
        initial = state[d, u+1]
        paths, clips = [], []
        for policy, idx in [('L',4), ('F',0)]:
            air = ref['air'][idx]
            if policy == 'L':
                np.testing.assert_equal(air, flow[d[:, None], t])
            pp, cc = [], []
            for arm, model in zip(ARMS, (full, masked, None)):
                p, c = rollout(initial, flow[d,u], exo[d[:,None],t], air, bank, upper, model, arm)
                if arm == 'N':
                    np.testing.assert_equal(p, ref['paths'][idx])
                pp.append(p)
                cc.append(c)
                rows.extend(daily_rows(fold, dates, policy+arm, p, obs, air))
            paths.append(pp)
            clips.append(cc)
        rows.extend(daily_rows(fold, dates, 'K', initial[:,None].repeat(8,1), obs))
        np.savez_compressed(out/f'fold{fold}.npz', paths=paths, clipped=clips, dates=dates, u=u,
                            policies=['L','F'], arms=ARMS, train=days[train])
    df = pd.DataFrame(rows, columns=['fold','date','arm',*ERRORS,*OUTCOMES,'tp','fp','fn'])
    df.to_csv(out/'daily.csv', index=False)
    rng = np.random.default_rng(0)
    starts = rng.integers(9, size=(3000,3,3))
    idx = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    rows = []
    for metric in ERRORS+OUTCOMES:
        wide = df.pivot(index=['fold','date'], columns='arm', values=metric)
        pairs = [('LM',a) for a in ('LN','LH','K')] if metric in ERRORS else [('F'+a,'L'+a) for a in ARMS]
        for left, right in pairs:
            v = (wide[left]-wide[right]).to_numpy()
            rows.append((metric,left,right,v.mean(),*np.quantile(v[idx].mean(1), [.025,.975])))
    tab = pd.DataFrame(rows, columns=['metric','left','right','mean','lo','hi'])
    tab.to_csv(out/'intervals.csv', index=False)
    print(tab.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--out', type=Path, default=ROOT/'e1352')
    args = parser.parse_args()
    smoke() if args.smoke else run(args.out)
