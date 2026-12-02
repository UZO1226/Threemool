"""Run four fixed checkpoints on the same dated disturbances as e1093 and e1094."""
import sys

import joblib
import numpy as np

from masked_policy import OUT, ROOT, T, UPDATES, evaluation, new, rollout
from evaluate_five import CONDITIONS, noise_for, world


def evaluate(seed, split):
    if split not in CONDITIONS:
        raise ValueError(split)
    dest = OUT / f'seed{seed}'
    target = dest / f'{split}.npz'
    if target.exists():
        return
    agents = []
    for u in UPDATES:
        agent = new(seed)
        agent.load(dest / str(u))
        agents.append(agent)
    model = joblib.load(ROOT / 'e225/feedback.joblib')
    env, floor, pairs, n = world(split)
    day, member = map(np.array, zip(*pairs))
    with np.load(ROOT / f'e1093/seed{seed}/{split}.npz') as previous:
        for key, expected in [('day', day), ('member', member), ('draws', evaluation.DRAWS), ('updates', UPDATES)]:
            np.testing.assert_array_equal(previous[key], expected)
    metrics, decisions = [], []
    for draw in evaluation.DRAWS:
        for agent in agents:
            agent.decisions = []
        _, hist = rollout(agents, env, model, floor, pairs, None, [False] * len(agents),
                          noise=noise_for(draw, n, pairs))
        metrics.append([T.base.metrics(h) for h in hist])
        recorded = np.stack([a.decisions for a in agents])
        flags, acts = recorded[..., 0].astype(bool), recorded[..., 1]
        assert not flags[:, 0].any() and not (acts[flags] == 0).any()
        # The first sample in a window sees the preceding 15-minute step's final NH4.
        for block in range(1, 7):
            np.testing.assert_array_equal(flags[:, block], hist[:, :, block * 12 - 1, 1] > .3)
        decisions.append(recorded)
    assert np.isfinite(metrics).all()
    tmp = target.with_suffix('.part.npz')
    np.savez_compressed(tmp, metrics=metrics, decisions=decisions, day=day, member=member,
                        draws=evaluation.DRAWS, updates=UPDATES)
    tmp.replace(target)
    print('scored', seed, split, flush=True)


if __name__ == '__main__':
    evaluate(int(sys.argv[1]), sys.argv[2])
