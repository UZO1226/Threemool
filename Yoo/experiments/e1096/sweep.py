"""Sweep one feedback threshold over paired closed-loop episodes."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1093'))
from five_inputs import ROOT, T, evaluation

OUT = ROOT / 'e1096'
THRESHOLDS = np.array([.3, .4, .5, .6, .8, 1., 1.5, 2.])
NAMES = [f't{x:.1f}' for x in THRESHOLDS] + ['001', '003', '111']
SPLITS = ('train', 'held', 'dev_raw', 'dev_refit')


def simulate(split, draw, smoke=False):
    dest = OUT / f'{split}_{draw}.npz'
    if dest.exists() and not smoke:
        return
    train, dev, env, floor = T.base.world('refit' if split == 'dev_refit' else 'raw')
    evaluation.reuse_identical_predictions(env)
    train_period = split in ('train', 'held')
    dates = train if train_period else dev
    indices = np.arange(len(dates))
    if split == 'train':
        indices = indices[:81]
    elif split == 'held':
        indices = indices[81:]
    if smoke:
        indices = indices[:2]
    pairs = [(dates[i], m) for i in indices for m in range(5)]
    model = joblib.load(ROOT / 'e225/feedback.joblib')
    jitter = T.p.timing.block_noise(draw, len(dates))[indices].repeat(5, axis=0)
    day, member = map(np.array, zip(*pairs))
    cuts = np.r_[THRESHOLDS, .3, .3, .3]
    above = np.array([2] * len(THRESHOLDS) + [1, 3, 1])
    metrics, actions, starts = [], [], []
    for first in range(0, len(NAMES), 4):
        ids = np.arange(first, min(first + 4, len(NAMES)))
        n = len(pairs)
        env.reset(pairs * len(ids))
        threshold = cuts[ids].repeat(n)
        other_action = above[ids].repeat(n)
        is_neutral = (ids == NAMES.index('111')).repeat(n)
        noise = np.tile(jitter, (len(ids), 1))
        steps, picks, levels = [], [], []
        for t in range(95):
            if t < 84 and t % 12 == 0:
                nh = env.state[:, 0].copy()
                act = np.where(is_neutral, 1, np.where((t == 0) | (nh <= threshold), 0, other_action))
                picks.append(act)
                levels.append(nh)
            scale = T.p.LEVELS[act, int(t % 12 >= 6)] + noise[:, t // 12] if t < 84 else 1.
            steps.append(T.p.advance(env, model, scale, floor)[1])
        metrics.extend(T.base.metrics(np.stack(steps, axis=1)).reshape(len(ids), n, 4))
        actions.extend(np.stack(picks, axis=1).reshape(len(ids), n, 7).astype('uint8'))
        starts.extend(np.stack(levels, axis=1).reshape(len(ids), n, 7))
    metrics = np.asarray(metrics)
    assert np.isfinite(metrics).all()
    world = 'refit' if split == 'dev_refit' else 'raw'
    archive = ROOT / 'e244' / f"{world}_{'train' if train_period else 'dev'}_0_0.npz"
    rows = (indices[:, None] * 5 + np.arange(5)).ravel()
    with np.load(archive) as z:
        np.testing.assert_array_equal(z['day'][rows], day)
        np.testing.assert_array_equal(z['member'][rows], member)
        np.testing.assert_allclose(metrics[-1], z['metrics'][list(z['draw']).index(draw), rows], atol=1e-7, rtol=0)
    if split != 'train':
        with np.load(ROOT / f'e251/{split}_{draw}.npz') as z:
            np.testing.assert_array_equal(z['day'][:len(day)], day)
            np.testing.assert_allclose(metrics[0], z['metrics'][list(z['codes']).index('002'), :len(day)], atol=1e-7, rtol=0)
    if smoke and split == 'train':
        original = T.rules.rollout('raw', 'train', draw, ['002','111'], smoke=True)
        ix = member < 4
        np.testing.assert_array_equal(day[ix], original['day'])
        np.testing.assert_allclose(metrics[[0,-1]][:,ix], original['metrics'], atol=1e-7, rtol=0)
    if not smoke:
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix('.part.npz')
        np.savez_compressed(tmp, names=NAMES, theta=THRESHOLDS, day=day, member=member,
                            draw=draw, metrics=metrics, actions=actions, start_nh=starts)
        tmp.replace(dest)
    print(split, draw, 'smoke' if smoke else 'complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=SPLITS)
    parser.add_argument('draw', type=int, choices=evaluation.DRAWS)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    simulate(args.split, args.draw, args.smoke)
