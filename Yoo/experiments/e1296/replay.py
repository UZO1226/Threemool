"""Replay controller time ranks with identical daily zone flows."""
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e30'))
from darrow_env import Dynamics

ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.environ.get('E1296_OUT', ROOT / 'e1296'))
ARMS = ('none', 'shield', 'risk')


def source_slots(volume, template):
    sorted_slots = np.argsort(volume, axis=-1, kind='stable')
    rank = np.argsort(np.argsort(template, axis=-1, kind='stable'), axis=-1, kind='stable')
    return np.take_along_axis(sorted_slots, rank, axis=-1)


def template(arm, seed, days):
    path = ROOT / 'e155/main' / f'log_train_v11_fcsrl_s{seed}_{arm}_1000.npz'
    with np.load(path) as z:
        keys = list(zip(z['day'], z['member']))
        lookup = {k: i for i, k in enumerate(keys)}
        assert len(lookup) == len(keys)
        rows = [lookup[d, m] for d in days for m in range(5)]
        return z['air'][rows].reshape(len(days), 5, 95)


def schedules(days, zone):
    volume = zone.sum(-1)[None, :, None, :]
    arms, ties = [], []
    for arm in ARMS:
        rates = np.stack([template(arm, seed, days) for seed in range(5)])
        assert np.isfinite(rates).all()
        slots = source_slots(volume, rates)
        np.testing.assert_array_equal(np.sort(slots, axis=-1), np.broadcast_to(np.arange(95), slots.shape))
        ties.append((np.diff(np.sort(rates, axis=-1), axis=-1) == 0).mean())
        arms.append(slots)
    return np.stack(arms), np.array(ties)


def run(which, smoke):
    path = {'legacy': 'e30/prepared/surrogate.pkl', 'mapped': 'e35/zone_fix/corrected_surrogate.pkl'}[which]
    model = Dynamics(ROOT / path)
    pick = slice(0, 1) if smoke else slice(None)
    with np.load(ROOT / 'e1287/inputs.npz') as z:
        days, blocks, state, exo, zone = [z[k][pick] for k in ('days','blocks','state','exo','zone')]
    zone = zone[:, :95]
    slots, ties = schedules(days, zone)
    _, _, day, member = np.indices(slots.shape[:-1]).reshape(4, -1)
    flows = zone[day[:, None], slots.reshape(-1,95)]
    np.testing.assert_allclose(flows.sum(1), zone.sum(1)[day], rtol=1e-12)
    with np.load(ROOT / f'e1287/{which}.npz') as z:
        np.testing.assert_array_equal(z['days'][pick], days)
        factual = z['factual'][pick]
    s = state[day, 0].copy()
    last = zone[day, 0]
    refday = np.repeat(np.arange(len(days)), 5)
    refmember = np.tile(np.arange(5), len(days))
    refstate = state[refday, 0].copy()
    quality = np.empty((len(s), 95, 2))
    for t in range(95):
        ref = model.step(refstate, exo[refday, t], zone[refday, t], zone[refday, max(t-1, 0)], refmember)
        refstate = np.maximum(0, state[refday, t+1] + (ref - factual[refday, refmember, t]))
        np.testing.assert_allclose(refstate, state[refday, t+1], rtol=0, atol=1e-9)
        pred = model.step(s, exo[day, t], flows[:, t], last, member)
        s = np.maximum(0, state[day, t+1] + (pred - factual[day, member, t]))
        quality[:, t, 0] = s[:, 0]
        quality[:, t, 1] = s[:, 2:].max(1)
        last = flows[:, t]
    assert np.isfinite(quality).all()
    if not smoke:
        with (OUT / f'{which}.npz').open('xb') as f:
            np.savez_compressed(f, days=days, blocks=blocks, slots=slots, ties=ties,
                                quality=quality.reshape(*slots.shape, 2))


def report():
    rows, daily = [], []
    for which in ('legacy','mapped'):
        with np.load(OUT / f'{which}.npz') as z:
            quality, days, blocks = z['quality'], z['days'], z['blocks']
            ties, slots = z['ties'], z['slots']
        minutes = 15 * (quality > [4, 2]).sum(-2).mean(axis=(1, 3))
        rng = np.random.default_rng(0)
        draws = np.column_stack([rng.choice(g,(3000,len(g))) for b in np.unique(blocks)
                                 for g in [np.flatnonzero(blocks == b)]])
        for a, arm in enumerate(ARMS):
            for d, date in enumerate(days):
                daily.append((which, arm, date, *minutes[a,d]))
            if a == 0:
                continue
            for j, metric in enumerate(('nh4','max_do')):
                diff = minutes[a,:,j] - minutes[0,:,j]
                lo, hi = np.quantile(diff[draws].mean(1), [.025,.975])
                rows.append((which, arm, metric, minutes[0,:,j].mean(), minutes[a,:,j].mean(),
                             diff.mean(), lo, hi, (slots[a] != slots[0]).mean(), ties[a],ties[0]))
    effects = pd.DataFrame(rows,columns='model arm metric base_min arm_min delta lo hi moved tie_fraction base_tie_fraction'.split())
    effects.to_csv(OUT/'effects.csv',index=False,mode='x')
    pd.DataFrame(daily,columns='model arm day nh4 max_do'.split()).to_csv(OUT/'daily.csv',index=False,mode='x')
    print(effects.to_string(index=False))


if __name__ == '__main__':
    np.testing.assert_array_equal(source_slots([[2,1,4,3]],[[1,1,3,2]]), [[1,0,2,3]])
    if sys.argv[1] == 'report':
        report()
    else:
        run(sys.argv[1], sys.argv[2:] == ['smoke'])
