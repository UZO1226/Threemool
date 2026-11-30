"""Pair e157 executed trajectories with same-actor shield-only controls."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = Path('/home/jio/fcsrl_src/results')
SIGNALS = ('air', 'nh4', 'do', 'v_nh4', 'v_do', 'used')
POLICIES = {
    'base': ('cut_only', 'fcsrl', 'shield'),
    'actor': ('actor_cut_only', 'fcsrl_actor', 'actor_shield'),
}


def trajectory(a, b):
    # One row is a matched day, member and seed. Concentrations are post-step.
    air = (a['air'] - b['air']) * .25
    nh = a['nh4'] - b['nh4']
    nmins = (a['v_nh4'] - b['v_nh4']) * 15
    dmins = (a['v_do'] - b['v_do']) * 15
    changes = np.flatnonzero(air != 0)
    material = np.flatnonzero(abs(air) >= .25)
    t = int(changes[0]) if len(changes) else len(air)
    for key in ('nh4', 'do', 'v_nh4', 'v_do'):
        np.testing.assert_array_equal(a[key][:t], b[key][:t])
    out = dict(t=t, material_t=int(material[0]) if len(material) else len(air),
               direction='same', eligible=False, full_air=air.sum(),
               full_nh_min=nmins.sum(), full_do_min=dmins.sum())
    if t == len(air):
        return out
    out['direction'] = 'down' if air[t] < 0 else 'up'
    if out['direction'] == 'up' or t + 4 > len(air):
        return out
    later = air[t+1:]
    up = np.maximum(later, 0)
    dn = np.minimum(later, 0)
    used = (a['used'][t+1:] != 0) | (b['used'][t+1:] != 0)
    out.update(eligible=True, up_later=up.sum(), down_later=dn.sum(),
               up_used=up[used].sum(), any_higher_15=nh[t] > 0,
               recovered=air.sum() >= 0)
    for tag, end in [('15m', t+1), ('1h', t+4), ('end', len(air))]:
        sl = slice(t, end)
        out.update({f'air_{tag}': air[sl].sum(), f'nh_{tag}': nh[end-1],
                    f'nhmin_{tag}': nmins[sl].sum(), f'domin_{tag}': dmins[sl].sum()})
    np.testing.assert_allclose(air[t] + up.sum() + dn.sum(), out['full_air'], atol=1e-8)
    return out


def batch(a, b):
    for key in ('day', 'member'):
        np.testing.assert_array_equal(a[key], b[key])
    assert len(set(zip(a['day'], a['member']))) == 200
    assert all(set(a['member'][a['day'] == d]) == set(range(5)) for d in np.unique(a['day']))
    for z in (a, b):
        assert all(z[k].shape == (200, 95) and np.isfinite(z[k]).all() for k in SIGNALS)
        np.testing.assert_array_equal(z['v_nh4'], z['nh4'] > 4)
        np.testing.assert_array_equal(z['v_do'], z['do'] > 2)
    for i, (day, member) in enumerate(zip(a['day'], a['member'])):
        row = trajectory({k: a[k][i] for k in SIGNALS}, {k: b[k][i] for k in SIGNALS})
        yield dict(day=day, member=member, **row)


def summarise(df):
    eligible = df[df.eligible]
    saved = eligible.air_1h < 0
    totals = dict(paths=len(df), down=(df.direction == 'down').sum(),
                  up=(df.direction == 'up').sum(), same=(df.direction == 'same').sum(),
                  match_1m3h=(df.t == df.material_t).sum(), eligible=len(eligible),
                  first_down_step_median=df.loc[df.direction == 'down','t'].median(),
                  nh_higher_15=eligible.any_higher_15.astype(bool).sum(),
                  recovered=eligible.recovered.astype(bool).sum(), saved_1h=saved.sum(),
                  recovered_after_1h=(saved & (eligible.air_end >= 0)).sum(),
                  up_later_used_pct=100 * eligible.up_used.sum() / eligible.up_later.sum()
                  if eligible.up_later.sum() else np.nan)
    for k in ('up_later','down_later','air_15m','air_1h','air_end','nh_15m','nh_1h',
              'nh_end','nhmin_15m','nhmin_1h','nhmin_end','domin_15m','domin_1h','domin_end'):
        totals[k] = eligible[k].mean()
    return totals


def run(root, out):
    source = pd.read_csv(HERE.parent / 'e157/seeds.csv').set_index(['model','arm','reference','seed'])
    rows, hashes = [], {}
    for model in ('v11', 'past148'):
        for policy, (arm, ctrl, reference) in POLICIES.items():
            for seed in range(5):
                p = root / f'e157/main/{model}_{seed}_{arm}.npz'
                q = root / f'e155/main/log_val_{model}_{ctrl}_s{seed}_shield_1000.npz'
                for path in (p, q):
                    hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
                with np.load(p) as az, np.load(q) as bz:
                    pair = pd.DataFrame(batch(dict(az), dict(bz)))
                m = pair[['full_air','full_nh_min','full_do_min']].mean().to_numpy()
                expected = source.loc[(model,arm,reference,seed)]
                np.testing.assert_allclose(m, expected[['air','nh4','do']].to_numpy() * [1, 14.25, 14.25], atol=1e-8, rtol=0)
                rows.append(pair.assign(model=model, policy=policy, seed=seed))
    full = pd.concat(rows, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    full.to_csv(out / 'paths.csv', index=False)
    (out / 'inputs.json').write_text(json.dumps(hashes, indent=2))
    for keys, name in [(['model','policy'], 'summary'), (['model','policy','seed'], 'by_seed')]:
        records = [dict(zip(keys, key), **summarise(g)) for key, g in full.groupby(keys, sort=False)]
        pd.DataFrame(records).to_csv(HERE / f'{name}.csv', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=RES)
    ap.add_argument('--out', type=Path, default=RES / 'e158/main')
    args = ap.parse_args()
    run(args.root, args.out)
