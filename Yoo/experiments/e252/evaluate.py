"""Evaluate the registered checkpoints with shared execution and sampling noise."""
from pathlib import Path
import sys

from repeated_states import reuse_identical_predictions

import joblib
import numpy as np
import pandas as pd
import torch

# e134 imports its historical e133 module under the name "trial".
import importlib.util
spec = importlib.util.spec_from_file_location('e252_trial', Path(__file__).with_name('trial.py'))
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)
ARMS, CHECKPOINTS, HERE, OUT = experiment.ARMS, experiment.CHECKPOINTS, experiment.HERE, experiment.OUT
base, new, p, rollout, rules = experiment.base, experiment.new, experiment.p, experiment.rollout, experiment.rules

CONDITIONS = ('held', 'dev_raw', 'dev_refit')
DRAWS = rules.DRAWS[1:]


def labels(condition):
    greedy = CHECKPOINTS if condition == 'held' else CHECKPOINTS[-1:]
    return [(arm, u, mode) for arm in ARMS for u, mode in
            [*((u, 'greedy') for u in greedy), (240, 'sampled')]]


def reference(condition, draw, days):
    with np.load(base.ROOT/f'e251/{condition}_{draw}.npz') as z:
        np.testing.assert_array_equal(z['day'], np.repeat(days, 5))
        np.testing.assert_array_equal(z['member'], np.tile(np.arange(5), len(days)))
        codes = list(z['codes'])
        return z['metrics'][codes.index('111')], z['metrics'][codes.index('002')]


def evaluate(seed, condition, smoke=False):
    dest = OUT/f'seed{seed}'
    path = dest/f'{condition}.npz'
    if path.exists() and not smoke:
        return
    tr, dev, env, floor = base.world('refit' if condition == 'dev_refit' else 'raw')
    reuse_identical_predictions(env)
    days = tr[81:] if condition == 'held' else dev
    eps = [(d, m) for d in days for m in range(5)]
    model = joblib.load(base.ROOT/'e225/feedback.joblib')
    specs = labels(condition)
    agents = []
    for arm, u, mode in specs:
        a = new(arm, seed)
        if smoke:
            with torch.no_grad():
                a.pi[-1].bias[1] = 100
        else:
            a.load(dest/arm/str(u))
        agents.append(a)
    results = []
    for draw in DRAWS[:1] if smoke else DRAWS:
        neutral, _ = reference(condition, draw, days)
        noise = p.timing.block_noise(draw, len(tr) if condition == 'held' else len(dev))
        noise = noise[-len(days):].repeat(5, axis=0)
        uniform = np.random.default_rng(3000000+draw).random((7, len(eps)))
        _, trace = rollout(agents, env, model, floor, eps, uniform,
                           [mode == 'sampled' for _, _, mode in specs], noise=noise)
        m = np.stack([base.metrics(h) for h in trace])
        if smoke:
            np.testing.assert_allclose(m, np.broadcast_to(neutral, m.shape), rtol=0, atol=1e-7)
        results.append(m)
    if not smoke:
        tmp = path.with_suffix('.part.npz')
        np.savez_compressed(tmp, day=np.repeat(days, 5), member=np.tile(np.arange(5), len(days)),
                            draws=DRAWS, arm=[s[0] for s in specs], update=[s[1] for s in specs],
                            mode=[s[2] for s in specs], metrics=results)
        tmp.replace(path)
    print(seed, condition, 'checked', flush=True)


def report():
    rows = []
    for condition in CONDITIONS:
        for seed in range(16):
            with np.load(OUT/f'seed{seed}/{condition}.npz') as z:
                day = z['day'][::5]
                np.testing.assert_array_equal(z['draws'], DRAWS)
                np.testing.assert_array_equal(z['day'], np.repeat(day, 5))
                np.testing.assert_array_equal(z['member'], np.tile(np.arange(5), len(day)))
                refs = [reference(condition, d, day) for d in DRAWS]
                neutral, target = (np.stack(x) for x in zip(*refs))
                threshold = .9*rules.relative(target, neutral)[:, :, 0].mean()
                vals = rules.relative(z['metrics'], neutral[:, None]).mean((0, 2))
                assert np.isfinite(vals).all()
                specs = list(zip(z['arm'], z['update'], z['mode']))
                assert specs == labels(condition)
                for (arm, u, mode), v in zip(specs, vals):
                    rows.append(dict(condition=condition, seed=seed, arm=arm, update=u, mode=mode,
                        **dict(zip(rules.COLS, v)), reference90=threshold,
                        reach=bool(v[0]>=threshold and v[1]<=.05), physical=bool(rules.physical(v))))
    scores = pd.DataFrame(rows)
    scores.to_csv(HERE/'scores.csv', index=False)
    held = scores.query("condition == 'held' and mode == 'greedy'")
    paired = held.groupby(['seed', 'arm']).reach.sum().unstack()
    (paired >= 2).to_csv(HERE/'paired.csv')
    print('Stable reach', (paired >= 2).sum().to_dict())
    final = scores[scores['update'] == 240]
    print(final.groupby(['condition', 'mode', 'arm'])[['reach', 'physical']].sum())


if __name__ == '__main__':
    if sys.argv[1] == 'report':
        report()
    elif sys.argv[1] == 'smoke':
        for condition in CONDITIONS:
            evaluate(0, condition, smoke=True)
    else:
        conditions = [sys.argv[2]] if len(sys.argv) == 3 else CONDITIONS
        for condition in conditions:
            if condition not in CONDITIONS:
                raise ValueError(f"Unknown evaluation period {condition}")
            evaluate(int(sys.argv[1]), condition)
