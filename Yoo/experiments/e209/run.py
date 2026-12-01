"""Replay one changed air command and compare associations before and after it."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e30'))
from darrow_env import Dynamics, load_days


def readouts(states):
    return np.column_stack((states[:, 0], states[:, 2:].max(axis=1)))


def replay(model, events, days):
    def batch(key, offset):
        return np.stack([days[e.day][key][e.step + offset] for e in events.itertuples()])

    def expand(x):
        return np.repeat(x, model.n_members, axis=0)

    def observe(states):
        return readouts(states).reshape(len(events), model.n_members, 2).mean(axis=1)

    members = np.tile(np.arange(model.n_members), len(events))
    start = batch('state', 0)
    origin = readouts(start)
    prior_zone = batch('zone', -1)
    past_pred = model.step(expand(batch('state', -1)), expand(batch('exo', -1)),
                           expand(prior_zone), expand(batch('zone', -2)), members)
    past_error = origin - observe(past_pred)
    frozen = batch('frac', 0) * prior_zone.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(frozen.sum(axis=1), prior_zone.sum(axis=1))
    actual_state = alternative_state = expand(start)
    actual_prev = alternative_prev = expand(prior_zone)
    rows = []
    for h in range(1, 17):
        exo = expand(batch('exo', h-1))
        zone = expand(batch('zone', h-1))
        alternative_zone = expand(frozen) if h == 1 else zone
        actual_state = model.step(actual_state, exo, zone, actual_prev, members)
        alternative_state = model.step(alternative_state, exo, alternative_zone, alternative_prev, members)
        actual_prev, alternative_prev = zone, alternative_zone
        if h in (1, 4, 8, 16):
            r, c = observe(actual_state), observe(alternative_state)
            measured = readouts(batch('state', h))
            for j, sensor in enumerate(('nh4', 'max_do')):
                rows.append(events.assign(h=h, sensor=sensor, r=r[:, j], c=c[:, j],
                                          observed=measured[:, j], initial=origin[:, j],
                                          past_error=past_error[:, j]))
    return pd.concat(rows, ignore_index=True)


def slope(stats):
    n, sx, sy, xx, xy = stats.T
    mx = np.divide(sx, n, out=np.zeros_like(sx), where=n > 0)
    ss = xx - mx*sx
    return np.divide(xy - mx*sy, ss, out=np.full_like(ss, np.nan), where=ss > 1e-14)


def summarize(frame):
    starts = np.random.default_rng(209).integers(0, 40, (10000, 8, 1))
    picked = (starts + np.arange(5)).reshape(-1, 40) % 40
    weights = np.column_stack([(picked == d).sum(axis=1) for d in range(40)])
    report = []
    both = frame.query("sensor=='nh4'").assign(direction='both')
    for labels, g in pd.concat([frame, both]).groupby(['period','model','sensor','direction','h']):
        x = g.r - g.c
        for name, y in [('forward', g.observed-g.c), ('past', g.past_error),
                        ('change', g.observed-g.initial)]:
            stats = pd.DataFrame(dict(n=1., sx=x, sy=y, xx=x*x, xy=x*y))
            daily = stats.groupby(g.date_index).sum().reindex(range(40), fill_value=0).to_numpy()
            point = slope(daily.sum(axis=0, keepdims=True))[0]
            sims = slope(weights @ daily)
            valid = np.isfinite(sims)
            lo, hi = np.quantile(sims[valid], [.025, .975]) if valid.any() else (np.nan, np.nan)
            report.append((*labels, name, len(g), g.day.nunique(), x.std(ddof=0), point, lo, hi, valid.sum()))
    return pd.DataFrame(report, columns=['period','model','sensor','direction','h','outcome',
                                         'events','days','sd_x','slope','lo','hi','valid'])


def run(root, out):
    split, days = load_days(root/'e139/main/prefix148/prepared/data.pkl')
    dates = split['train'] + split['val']
    assert dates == sorted(set(dates)) and len(dates) == 188
    old = pd.read_csv(root/'e208/predictions.csv')
    frames = []
    for model, path in [('raw','e139/main/prefix108/prepared'), ('refit','e198/prefix108')]:
        dynamics = Dynamics(root/path/'surrogate.pkl')
        for period, calendar in [('early',dates[108:148]), ('late',dates[148:])]:
            source = old.query("model==@model and period==@period and step>=2 and step<=79")
            events = source.query("sensor=='nh4'")[['day','date_index','step','change','direction']]
            assert all(calendar[i]==d for i,d in zip(events.date_index,events.day))
            values = replay(dynamics, events, days)
            check = values.query('h==1').merge(source, on=['day','step','sensor'], validate='one_to_one')
            assert len(check) == 2*len(events)
            np.testing.assert_allclose(check[['r','c','observed','initial']],
                                       check[['recorded','previous','actual','persist']], atol=1e-10, rtol=0)
            frames.append(values.assign(period=period, model=model))
    out.mkdir(exist_ok=True, parents=True)
    records = pd.concat(frames, ignore_index=True)
    report = summarize(records)
    records.to_csv(out/'trajectories.csv', index=False)
    report.to_csv(out/'slopes.csv', index=False)
    print(records.drop_duplicates(['day','step']).groupby(['period','direction']).size())
    print(report.query("sensor=='max_do' and direction=='down' and h==1").round(3).to_string(index=False))
    print(report.query("sensor=='nh4' and direction=='both' and period=='late' and outcome=='forward'").round(3).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
