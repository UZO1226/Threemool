"""Condition the feasibility test on training dates and replay both locked selections."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e250'))
import policies as rules

OUT = rules.p.base.ROOT / 'e253'
ROLES = ('overall', 'low')


def training_days():
    groups = []
    for g in range(16):
        with np.load(rules.OUT/f'train_{g}.npz') as z:
            assert list(z['codes']) == rules.CODES[g*4:g*4+4]
            days = z['day'][::4][:81]
            if g == 0:
                dates = days.copy()
            np.testing.assert_array_equal(z['day'][:324], np.repeat(dates, 4))
            np.testing.assert_array_equal(z['member'][:324], np.tile(np.arange(4), 81))
            groups.append(z['metrics'][:, :324].reshape(4, 81, 4, 4).mean(2))
    assert list(dates) == sorted(set(dates)) and len(dates) == 81
    return dates, np.concatenate(groups)


def choose(load, savings, nh):
    boundary = np.quantile(load, 1/3)
    mask = load <= boundary
    profit = savings.mean(1)
    feasible = np.stack([nh.mean(1), nh[:, mask].mean(1)]) <= .05
    assert feasible[:, rules.CODES.index('111')].all()
    indices = np.where(feasible, profit, -np.inf).argmax(1)
    return indices, feasible.sum(1), mask, boundary


def select():
    OUT.mkdir(exist_ok=True)
    days, m = training_days()
    neutral = m[rules.CODES.index('111')]
    load = neutral[:, 1]
    savings = neutral[:, 0]-m[:, :, 0]
    nh = m[:, :, 1]-load
    idx, counts, low, boundary = choose(load, savings, nh)
    picked = {role: rules.CODES[i] for role, i in zip(ROLES, idx)}
    assert picked['overall'] == json.loads((OUT.parent/'e251/reference.json').read_text())['code']
    lock = dict(choices=picked, eligible=counts.tolist(), boundary=boundary, days=days[low].tolist())
    path = OUT/'selection.json'
    if path.exists():
        assert lock == json.loads(path.read_text())
    path.write_text(json.dumps(lock, indent=2)+'\n')
    rng = np.random.default_rng(253)
    freq = np.zeros((2, len(rules.CODES)), dtype=int)
    for _ in range(2000):
        draw = ((rng.integers(81, size=(21, 1))+np.arange(4))%81).ravel()[:81]
        best, _, _, _ = choose(load[draw], savings[:, draw], nh[:, draw])
        freq[np.arange(2), best] += 1
    assert (freq.sum(1) == 2000).all()
    pd.DataFrame(dict(code=rules.CODES, saved_m3=savings.mean(1), overall_nh=nh.mean(1),
                      low_nh=nh[:, low].mean(1), overall_selected=freq[0], low_selected=freq[1])).to_csv(
                          HERE/'selection.csv', index=False)
    print(picked, counts.tolist(), boundary, int(low.sum()), flush=True)


def replay(world, draw):
    record = json.loads((OUT/'selection.json').read_text())
    codes = sorted(set(record['choices'].values()) | {'111'})
    data = rules.rollout(world, 'dev', draw, codes)
    with np.load(OUT.parent/f'e251/dev_{world}_{draw}.npz') as prior:
        np.testing.assert_array_equal(data['day'], prior['day'])
        np.testing.assert_array_equal(data['member'], prior['member'])
        for i, c in enumerate(codes):
            if c in prior['codes']:
                np.testing.assert_allclose(data['metrics'][i], prior['metrics'][list(prior['codes']).index(c)],
                                           rtol=0, atol=1e-7)
    path = OUT/f'{world}_{draw}.npz'
    tmp = path.with_suffix('.part.npz')
    np.savez_compressed(tmp, **data)
    tmp.replace(path)
    print(world, draw, 'verified', flush=True)


def report():
    choices = json.loads((OUT/'selection.json').read_text())['choices']
    rows, matched = [], []
    for world in ('raw', 'refit'):
        draws = []
        for draw in rules.DRAWS[1:]:
            with np.load(OUT/f'{world}_{draw}.npz') as z:
                codes = list(z['codes'])
                assert codes == sorted(set(choices.values()) | {'111'})
                assert z['metrics'].shape == (len(codes), 170, 4)
                draws.append(z['metrics'])
        values = np.stack(draws, axis=1)
        neutral = values[codes.index('111')]
        by_role = [values[codes.index(choices[role])] for role in ROLES]
        gaps = [(neutral[..., 0]-v[..., 0]).mean() for v in by_role]
        for role, m, gap in zip(ROLES, by_role, gaps):
            diff = rules.relative(m, neutral).mean((0, 1))
            rows.append(dict(world=world, role=role, code=choices[role], saved_m3=gap,
                             **dict(zip(rules.COLS, diff)), passed=bool(rules.physical(diff))))
        if min(gaps) <= 0:
            matched.append(dict(world=world, comparable=False))
            continue
        w = np.min(gaps)/np.asarray(gaps)
        mix = [neutral + prob*(v-neutral) for prob, v in zip(w, by_role)]
        delta = (mix[1]-mix[0]).mean((0, 1))
        assert abs(delta[0]) < 1e-7
        matched.append(dict(world=world, comparable=True, overall_weight=w[0], low_weight=w[1],
                            matched_saved_m3=min(gaps), air_diff_m3=delta[0], nh=delta[1],
                            nh_min=delta[2], do_min=delta[3]))
    scores = pd.DataFrame(rows)
    scores.to_csv(HERE/'scores.csv', index=False)
    pd.DataFrame(matched).to_csv(HERE/'matched.csv', index=False)
    print(scores.to_string(index=False))


if __name__ == '__main__':
    if sys.argv[1] == 'select':
        select()
    elif sys.argv[1] == 'report':
        report()
    elif sys.argv[1] == 'replay':
        replay(sys.argv[2], int(sys.argv[3]))
