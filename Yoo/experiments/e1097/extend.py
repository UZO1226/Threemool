"""Directly simulate three additional NH4 thresholds and an archived control."""
from pathlib import Path
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1096'))
from sweep import ROOT, SPLITS, T, evaluation

OUT = ROOT / 'e1097'
EXTRA = np.array([.1, .2, .35, .3])


def run(split, draw, smoke=False):
    if split not in SPLITS or draw not in evaluation.DRAWS:
        raise ValueError((split, draw))
    target = OUT / f'{split}_{draw}.npz'
    if target.exists() and not smoke:
        return
    train, dev, env, floor = T.base.world('refit' if split == 'dev_refit' else 'raw')
    evaluation.reuse_identical_predictions(env)
    dates = train if split in ('train', 'held') else dev
    with np.load(ROOT / f'e1096/{split}_{draw}.npz') as z:
        day = z['day'][::5]
        if smoke:
            day = day[:2]
        n = len(day) * 5
        control = list(z['names']).index('t0.3')
        control_metrics = z['metrics'][control, :n]
        control_actions = z['actions'][control, :n]
        control_states = z['start_nh'][control, :n]
        members = z['member'][:n]
        np.testing.assert_array_equal(members, np.tile(np.arange(5), len(day)))
    pairs = list(zip(np.repeat(day, 5), members))
    idx = [list(dates).index(d) for d in day]
    noise = T.p.timing.block_noise(draw, len(dates))[idx].repeat(5, axis=0)
    model = joblib.load(ROOT / 'e225/feedback.joblib')
    env.reset(pairs * len(EXTRA))
    scales = EXTRA.repeat(n)
    jitter = np.tile(noise, (len(EXTRA), 1))
    starts, decisions, trace = [], [], []
    for t in range(95):
        if t < 84 and t % 12 == 0:
            nh = env.state[:, 0].copy()
            action = np.where((t == 0) | (nh <= scales), 0, 2)
            starts.append(nh)
            decisions.append(action)
        factor = T.p.LEVELS[action, int(t % 12 >= 6)] + jitter[:, t//12] if t < 84 else 1.
        trace.append(T.p.advance(env, model, factor, floor)[1])
    m = T.base.metrics(np.stack(trace, axis=1)).reshape(4, n, 4)
    a = np.stack(decisions, axis=1).reshape(4, n, 7).astype('uint8')
    h = np.stack(starts, axis=1).reshape(4, n, 7)
    np.testing.assert_allclose(m[-1], control_metrics, atol=1e-7, rtol=0)
    np.testing.assert_allclose(h[-1], control_states, atol=1e-7, rtol=0)
    np.testing.assert_array_equal(a[-1], control_actions)
    assert np.isfinite(m).all() and np.isfinite(h).all()
    if not smoke:
        OUT.mkdir(exist_ok=True)
        tmp = target.with_suffix('.part.npz')
        np.savez_compressed(tmp, theta=EXTRA, day=np.repeat(day, 5), member=members, draw=draw,
                            metrics=m, actions=a, start_nh=h)
        tmp.replace(target)
    print(split, draw, 'smoke verified' if smoke else 'verified', flush=True)


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]), '--smoke' in sys.argv)
