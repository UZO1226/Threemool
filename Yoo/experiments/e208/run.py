"""Score 15 minute water forecasts after recorded changes in total aeration."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e30'))
from darrow_env import Dynamics, load_days

SENSORS = ('nh4', 'do1', 'do2', 'do3', 'max_do')


def sensors(state):
    return np.column_stack((state[:, 0], state[:, 2:5], state[:, 2:5].max(axis=1)))


def event_table(days, dates, threshold):
    records = []
    for i, day in enumerate(dates):
        g = days[day]
        np.testing.assert_allclose(g['air'], g['zone'].sum(axis=1))
        changes = np.diff(g['air'][:-1])
        for t in np.flatnonzero(abs(changes) >= threshold) + 1:
            records.append((day, i, t, changes[t-1]))
    return pd.DataFrame(records, columns=['day', 'date_index', 'step', 'change'])


def predictions(model, events, days):
    def batch(key, offset=0):
        return np.stack([days[e.day][key][e.step + offset] for e in events.itertuples()])

    state = batch('state')
    exo = batch('exo')
    zone = batch('zone')
    previous = batch('zone', -1)
    stale = batch('frac') * previous.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(stale.sum(axis=1), previous.sum(axis=1))
    np.testing.assert_allclose(zone.sum(axis=1)-stale.sum(axis=1), events.change)
    estimates = {'actual': sensors(batch('state', 1)), 'persist': sensors(state)}
    for label, flow in [('recorded', zone), ('previous', stale)]:
        members = [sensors(model.step(state, exo, flow, previous, np.full(len(state), m)))
                   for m in range(model.n_members)]
        assert len(members) == 5
        estimates[label] = np.mean(members, axis=0)
    return pd.concat([events.assign(sensor=name, **{k:v[:,j] for k,v in estimates.items()})
                      for j, name in enumerate(SENSORS)], ignore_index=True)


def summarize(forecasts, calendars):
    starts = np.random.default_rng(208).integers(0, 40, (10000, 8, 1))
    idx = (starts + np.arange(5)).reshape(-1, 40) % 40
    keys = ['period', 'model', 'direction', 'sensor']
    scores = []
    for labels, frame in forecasts.groupby(keys):
        cols = ['recorded', 'previous', 'persist']
        errors = frame[cols].sub(frame.actual, axis=0).abs()
        daily = errors.groupby(frame.day).mean().reindex(calendars[labels[0]])
        row = dict(zip(keys, labels), events=len(frame), days=frame.day.nunique())
        row.update(daily.mean().to_dict())
        for key in cols[1:]:
            delta = (daily.recorded - daily[key]).to_numpy()
            sampled = delta[idx]
            count = np.isfinite(sampled).sum(axis=1)
            means = np.nansum(sampled, axis=1)[count > 0] / count[count > 0]
            row['delta_'+key] = np.nanmean(delta)
            row['lo_'+key], row['hi_'+key] = np.quantile(means, [.025, .975])
        scores.append(row)
    return pd.DataFrame(scores)


def run(root, out):
    split, days = load_days(root/'e139/main/prefix148/prepared/data.pkl')
    dates = split['train'] + split['val']
    assert dates == sorted(set(dates)) and len(dates) == 188
    changes = np.concatenate([abs(np.diff(days[d]['air'][:-1])) for d in dates[:108]])
    threshold = max(500., np.quantile(changes, .9))
    calendars = {'early': dates[108:148], 'late': dates[148:]}
    output = []
    for name, path in [('raw', 'e139/main/prefix108/prepared'), ('refit', 'e198/prefix108')]:
        model = Dynamics(root/path/'surrogate.pkl')
        for period, calendar in calendars.items():
            events = event_table(days, calendar, threshold)
            if len(events):
                rows = predictions(model, events, days)
                output.append(rows.assign(model=name, period=period,
                                          direction=np.where(rows.change > 0, 'up', 'down')))
    out.mkdir(exist_ok=True, parents=True)
    print('Threshold (m3/h)', threshold)
    if not output:
        print('No eligible events. All comparisons unevaluable.')
        return
    records = pd.concat(output, ignore_index=True)
    summary = summarize(records, calendars)
    records.to_csv(out/'predictions.csv', index=False)
    summary.to_csv(out/'scores.csv', index=False)
    primary = summary.query("sensor == 'max_do'")
    print(primary.to_string(index=False))
    print('Supported out of 8', ((primary.hi_previous < 0) & (primary.hi_persist < 0)).sum())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    run(args.root, args.out)
