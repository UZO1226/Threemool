"""Replay 48 saved controllers in each of the reciprocal GBM fits."""
import argparse
import hashlib
from pathlib import Path
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1093'))
from five_inputs import ROOT, T, evaluation, rollout as masked_rollout
sys.path.insert(0, str(HERE.parent / 'e1103'))
from crossed import SELECT, SEEDS

OUT = ROOT / 'e1104'
ARMS = ('full', 'frozen', 'five')
DRAW = 24401


def archive(arm, seed, condition, selected):
    source = 'e1093' if arm == 'five' else 'e252'
    with np.load(ROOT / source / f'seed{seed}' / f'{condition}.npz') as z:
        np.testing.assert_array_equal(z['draws'], np.arange(DRAW, DRAW + 8))
        if arm == 'five':
            (idx,) = np.flatnonzero(z['updates'] == 240)
        else:
            (idx,) = np.flatnonzero((z['arm'] == arm) & (z['mode'] == 'greedy') & (z['update'] == 240))
        indices = (5 * selected[:, None] + np.arange(5)).ravel()
        np.testing.assert_array_equal(z['member'][indices], np.tile(np.arange(5), len(selected)))
        days = z['day'][indices].reshape(-1, 5)
        np.testing.assert_array_equal(days, np.repeat(days[:, :1], 5, axis=1))
        return z['metrics'][:, idx][:, indices].reshape(8, -1, 5, 4), days[:, 0]


def simulate(variant, fit_seed):
    dest = OUT / f'{variant}_{fit_seed}.npz'
    OUT.mkdir(exist_ok=True)
    with np.load(ROOT/'e1103'/dest.name) as z:
        days, digest = z['day'], z['sha256'].item()
    if dest.exists():
        with np.load(dest) as z:
            assert z['metrics'].shape == (3, 16, 54, 5, 4) and z['sha256'].item() == digest
            assert z['draw'].item() == DRAW
            np.testing.assert_array_equal(z['day'], days)
        return
    train, dev, env, floor = T.base.world('raw')
    np.testing.assert_array_equal(days, [*train[81:], *(dev[i] for i in SELECT)])
    if variant == 'A' and fit_seed in (0, 198):
        folder = ROOT / ('e139/main/prefix108/prepared' if fit_seed == 0 else 'e198/prefix108')
    else:
        folder = ROOT / 'e1103' / f'{variant}_{fit_seed}'
    model_path = folder / 'surrogate.pkl'
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == digest
    env.dyn = type(env.dyn)(model_path)
    evaluation.reuse_identical_predictions(env)
    feedback = joblib.load(ROOT / 'e225/feedback.joblib')
    eps = [(d, m) for d in days for m in range(5)]
    noise = np.vstack([T.p.timing.block_noise(DRAW, len(train))[81:],
                       T.p.timing.block_noise(DRAW, len(dev))[SELECT]]).repeat(5, axis=0)
    output = []
    for arm in ARMS:
        agents = []
        for s in range(16):
            a = T.new('frozen' if arm == 'five' else arm, s)
            ckpt = ROOT / ('e1093' if arm == 'five' else 'e252') / f'seed{s}'
            a.load((ckpt if arm == 'five' else ckpt / arm) / '240')
            agents.append(a)
        rollout = masked_rollout if arm == 'five' else T.rollout
        _, trace = rollout(agents, env, feedback, floor, eps, None, [False]*16, noise=noise)
        metrics = np.stack([T.base.metrics(h).reshape(54, 5, 4) for h in trace])
        assert np.isfinite(metrics).all()
        if variant == 'A' and fit_seed in (0, 198):
            splits = [('dev_raw' if fit_seed == 0 else 'dev_refit', SELECT, slice(27, None))]
            if fit_seed == 0:
                splits.append(('held', np.arange(27), slice(0, 27)))
            for cond, selected, sl in splits:
                for s in range(16):
                    old, labels = archive(arm, s, cond, selected)
                    np.testing.assert_array_equal(labels, days[sl])
                    np.testing.assert_allclose(metrics[s, sl], old[0], atol=1e-7, rtol=0)
        output.append(metrics)
        print(variant, fit_seed, arm, 'complete', flush=True)
    tmp = dest.with_suffix('.part.npz')
    np.savez_compressed(tmp, metrics=output, arm=ARMS, policy_seed=np.arange(16),
                        day=days, member=np.arange(5), draw=DRAW, sha256=digest)
    tmp.replace(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('variant', choices=['A', 'B'])
    parser.add_argument('fit_seed', type=int, choices=SEEDS)
    args = parser.parse_args()
    simulate(args.variant, args.fit_seed)
