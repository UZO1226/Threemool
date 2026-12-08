"""Replay a single advance with a shared opening and bounded repayment."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e1287'))
from replay import root, models, Dynamics

out = Path(os.getenv('E1319_OUT', root / 'e1319'))
lags = np.arange(4, 13)
names = ['U', 'L', *map(str, lags), 'H']
candidates = [0, *range(2, 11)]


def simulate(model, smoke):
    subset = slice(0, 1) if smoke else slice(None)
    with np.load(root / 'e1287/inputs.npz') as z:
        days, blocks, obs, exo, zone = [z[k][subset] for k in ('days', 'blocks', 'state', 'exo', 'zone')]
    with np.load(root / f'e1287/{model}.npz') as z:
        factual = z['factual'][subset]
    dynamics = Dynamics(models[model])
    d, m = np.indices((len(days), 5)).reshape(2, -1)
    count = len(d)
    day = np.tile(d, len(names))
    member = np.tile(m, len(names))
    current = obs[day, 0]
    previous = zone[day, 0]
    states = np.empty((len(names), len(days), 5, 95, 5))
    flows = np.empty_like(states)
    opening = np.full(count, -1)
    sensor_lag = np.full(count, -1)
    debt = np.zeros((10, count))
    for t in range(95):
        raw = zone[d, t]
        volume = raw.sum(-1) / 4
        baseline = current[:count]
        start = ((opening < 0) & (t <= 78) & (volume > 0)
                 & (baseline[:, 0] > 4) & (baseline[:, 2:].max(-1) <= 2))
        opening[start] = t
        age = t - opening
        choose = ((opening >= 0) & (sensor_lag < 0) & (age >= 4)
                  & ((current[-count:, 0] <= 4) | (age == 12)))
        sensor_lag[choose] = age[choose]
        fixed_due = age[None, :] >= lags[:, None]
        due = np.vstack([fixed_due, sensor_lag >= 0])
        capacity = .018 * volume
        payment = np.where(due, np.minimum(debt, capacity), 0)
        transfer = np.where(start, capacity, 0) - payment
        debt += transfer
        ratio = np.divide(transfer, volume, out=np.zeros_like(transfer), where=volume > 0)
        multiplier = np.vstack([np.full(count, .982), np.ones(count), .982 + ratio])
        applied = (multiplier[:, :, None] * raw).reshape(-1, 5)
        pred = dynamics.step(current, exo[day, t], applied, previous, member)
        current = np.maximum(0, obs[day, t+1] + (pred - factual[day, member, t]))
        previous = applied
        states[:, :, :, t] = current.reshape(len(names), len(days), 5, 5)
        flows[:, :, :, t] = applied.reshape(len(names), len(days), 5, 5)
    with np.load(root / f'e1302/{model}.npz') as z:
        np.testing.assert_array_equal(z['days'][subset], days)
        np.testing.assert_array_equal(z['states'][:2, subset], states[[1, 0]])
    assert np.isfinite(states).all() and abs(debt).max() < 1e-8
    choice = np.where(opening < 0, 0, sensor_lag - 2)
    selected = states[choice, d, m]
    np.testing.assert_array_equal(states[-1, d, m], selected)
    np.testing.assert_array_equal(flows[-1, d, m], flows[choice, d, m])
    print(model, len(days), 'days, openings', int((opening >= 0).sum()), 'max balance', abs(debt).max())
    if not smoke:
        with (out / f'{model}.npz').open('xb') as f:
            np.savez_compressed(f, days=days, blocks=blocks, arms=names, states=states, flows=flows,
                                opening=opening.reshape(-1,5), sensor_lag=sensor_lag.reshape(-1,5),
                                terminal=debt.reshape(10,len(days),5))


def report():
    effects, counts, daily = [], [], []
    for model in models:
        with np.load(out / f'{model}.npz') as z:
            days, blocks, states, flows, opening = [z[k] for k in ('days','blocks','states','flows','opening')]
        air = flows.sum((-1, -2)) / 4
        gap = 100 * np.max(abs(air[candidates + [11]] / air[0] - 1))
        assert gap <= .01
        nh = 15 * (states[..., 0] > 4).sum(-1)
        do = 15 * (states[..., 2:].max(-1) > 2).sum(-1)
        minimum_nh = nh[candidates].min(0)
        minimum_do = do[candidates].min(0)
        joint = ((nh[candidates] == minimum_nh) & (do[candidates] == minimum_do)).any(0)
        improve = ((nh[candidates] < nh[0]) & (do[candidates] <= do[0])).any(0)
        for i, date in enumerate(days):
            counts.append([model,date,(opening[i] >= 0).sum(),joint[i].sum(),improve[i].sum(),
                           (minimum_nh[i]<nh[0,i]).sum(),(minimum_do[i]<do[0,i]).sum()])
        values = np.stack((np.concatenate([nh, minimum_nh[None]]),
                           np.concatenate([do, minimum_do[None]])), axis=-1).mean(2)
        rng = np.random.default_rng(0)
        groups = [np.flatnonzero(blocks == g) for g in np.unique(blocks)]
        draw = np.column_stack([rng.choice(g, (3000, len(g))) for g in groups])
        for k, label in enumerate([*names, 'minimum']):
            for i, date in enumerate(days):
                # All candidates have U's volume within the checked roundoff.
                volume = air[k, i].mean() if k < len(names) else air[0, i].mean()
                daily.append([model,date,label,*values[k,i],volume])
            for base in (0, 1):
                if k == base or k == 1: continue
                diff = values[k] - values[base]
                ci = np.quantile(diff[draw].mean(1), [.025,.975], axis=0)
                for j, metric in enumerate(('nh4', 'max_do')):
                    effects.append([model,label,names[base],metric,diff[:,j].mean(),*ci[:,j]])
        print(model,'max gap %',gap,'savings %',100*(1-air[0].mean()/air[1].mean()),flush=True)
    for file,rows,columns in [
        ('effects',effects,'model arm base metric delta lo hi'),
        ('daily',daily,'model date arm nh4 max_do air'),
        ('opportunities',counts,'model date openings joint_min strict_nh4_no_do nh4_better do_better')]:
        pd.DataFrame(rows,columns=columns.split()).to_csv(out/f'{file}.csv',index=False,mode='x')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=[*models, 'report'])
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.mode == 'report':
        report()
    else:
        simulate(args.mode,args.smoke)
