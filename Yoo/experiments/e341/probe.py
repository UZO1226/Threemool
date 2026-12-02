"""Test the effect of changing only the actor's observation at decision time."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e254'))
from flow_cost import T, evaluation, OUT as CHECKPOINTS, ROOT

OUT = ROOT / 'e341'
COLUMNS = {'original': (), 'do': (2, 3, 4), 'other': (1, 10), 'joint': (1, 2, 3, 4, 10)}


class Probe:
    def __init__(self, policy, columns=(), bounds=None):
        self.policy = policy
        self.obs_normalizer = policy.obs_normalizer
        self._t = policy._t
        self.columns = list(columns)
        self.bounds = bounds
        self.seen = []
        self.original_actions = []
        self.actions = []

    def dist(self, obs):
        self.seen.append(obs.numpy().copy())
        original = self.policy.dist(obs)
        chosen = original
        if self.columns:
            indices = self.columns
            limited = obs.clone()
            limited[:, indices] = torch.clamp(obs[:, indices], self.bounds[0, indices],
                                              self.bounds[1, indices])
            chosen = self.policy.dist(limited)
        self.original_actions.append(original.probs[:, 0].argmax(-1).numpy())
        self.actions.append(chosen.probs[:, 0].argmax(-1).numpy())
        return chosen


def frozen(seed):
    agent = T.new('frozen', seed)
    agent.load(CHECKPOINTS / f'seed{seed}/low/240')
    return agent


def calibrate(seed):
    tr, _, env, floor = T.base.world('raw')
    evaluation.reuse_identical_predictions(env)
    days = tr[:81]
    eps = [(d, m) for d in days for m in range(4)]
    probe = Probe(frozen(seed))
    T.rollout([probe], env, joblib.load(ROOT/'e225/feedback.joblib'), floor, eps,
              None, [False])
    seen = np.stack(probe.seen)
    assert seen.shape == (7, 324, 13) and np.isfinite(seen).all()
    bounds = np.quantile(seen.reshape(-1, 13), [.01, .99], axis=0).astype(np.float32)
    return dict(train_obs=seen, bounds=bounds, train_day=np.repeat(days, 4),
                train_member=np.tile(np.arange(4), len(days)))


def run(seed, world, smoke):
    target = OUT / f'seed{seed}/{world}.npz'
    if target.exists() and not smoke:
        return
    agent = frozen(seed)
    fit = calibrate(seed)
    bounds = torch.from_numpy(fit['bounds'])
    _, days, env, floor = T.base.world(world)
    evaluation.reuse_identical_predictions(env)
    model = joblib.load(ROOT/'e225/feedback.joblib')
    eps = [(d,m) for d in days for m in range(5)]
    metrics, inputs, original, actions = [], [], [], []
    with np.load(CHECKPOINTS/f'seed{seed}/dev_{world}.npz') as archive:
        np.testing.assert_array_equal(archive['day'], np.repeat(days,5))
        np.testing.assert_array_equal(archive['member'], np.tile(np.arange(5),len(days)))
        np.testing.assert_array_equal(archive['draws'], evaluation.DRAWS)
        matchup = np.flatnonzero((archive['arm']=='low') & (archive['mode']=='greedy')).item()
        for j, draw in enumerate(evaluation.DRAWS[:1] if smoke else evaluation.DRAWS):
            probes = [Probe(agent, cols, bounds) for cols in COLUMNS.values()]
            noise = T.p.timing.block_noise(draw,len(days)).repeat(5, axis=0)
            _, trace = T.rollout(probes, env, model, floor, eps, None, [False]*4, noise=noise)
            m = np.stack([T.base.metrics(h) for h in trace])
            np.testing.assert_allclose(m[0],archive['metrics'][j,matchup],atol=1e-7,rtol=0)
            x = np.stack([p.seen for p in probes])
            a = np.stack([p.actions for p in probes])
            b = np.stack([p.original_actions for p in probes])
            assert np.isfinite(x).all() and np.isfinite(m).all()
            for i, cols in enumerate(COLUMNS.values()):
                tail = (x[i] < fit['bounds'][0]) | (x[i] > fit['bounds'][1])
                assert not ((a[i]!=b[i]) & ~tail[:,:,list(cols)].any(-1)).any()
            metrics.append(m)
            inputs.append(x)
            actions.append(a)
            original.append(b)
    if not smoke:
        target.parent.mkdir(exist_ok=True,parents=True)
        tmp = target.with_suffix('.part.npz')
        np.savez_compressed(tmp, **fit, metrics=metrics, inputs=inputs,
                            original=original, actions=actions, arm=list(COLUMNS),
                            day=np.repeat(days,5),member=np.tile(np.arange(5),len(days)),
                            draws=evaluation.DRAWS)
        tmp.replace(target)
    print(seed,world,'smoke' if smoke else 'complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('seed',type=int)
    parser.add_argument('world',choices=['raw','refit'])
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    run(args.seed,args.world,args.smoke)
