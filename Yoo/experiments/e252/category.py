"""Replay e251's saved categorical probabilities under the e252 execution protocol."""
import sys
from repeated_states import reuse_identical_predictions

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import importlib.util

# Legacy DARROW components also import a module named evaluate.
spec = importlib.util.spec_from_file_location('e252_evaluation', Path(__file__).with_name('evaluate.py'))
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)
DRAWS, CONDITIONS, OUT, HERE = evaluation.DRAWS, evaluation.CONDITIONS, evaluation.OUT, evaluation.HERE
rules, base, p, reference = evaluation.rules, evaluation.base, evaluation.p, evaluation.reference

PROB = np.stack([np.load(base.ROOT/f'e251/seed{s}/complete.npz')['probability'][-3:]
                 for s in range(16)]).astype('float64')


def run(cond, draw):
    dest = OUT/f'category_{cond}_{draw}.npz'
    if dest.exists():
        return
    tr, dev, env, floor = base.world('refit' if cond == 'dev_refit' else 'raw')
    reuse_identical_predictions(env)
    days = tr[81:] if cond == 'held' else dev
    eps = [(d, m) for d in days for m in range(5)]
    n = len(eps)
    model = joblib.load(base.ROOT/'e225/feedback.joblib')
    noise = p.timing.block_noise(draw, len(tr) if cond == 'held' else len(dev))[-len(days):].repeat(5, axis=0)
    uniform = np.random.default_rng(3000000+draw).random((7, n))
    codes = np.unique(PROB.argmax(-1).reshape(-1, 3), axis=0)
    probs = np.concatenate([np.eye(4)[codes], PROB[:, -1]], axis=0)
    groups = np.arange(len(probs))[:, None]
    env.reset(eps*len(probs))
    trace = []
    for t in range(95):
        if t < 84 and t%12 == 0:
            g = np.where(env.state[:, 0].reshape(-1, n) <= .3, 0, 1 if t == 0 else 2)
            rows = probs[groups, g, :]
            a = rows.argmax(-1)
            a[-16:] = (rows[-16:].cumsum(-1) < uniform[t//12, :, None]).sum(-1).clip(0, 3)
        scale = (p.LEVELS[a.ravel(), int(t%12 >= 6)]+np.tile(noise[:, t//12], len(probs))
                 if t < 84 else 1.)
        trace.append(p.advance(env, model, scale, floor)[1])
    m = base.metrics(np.stack(trace, 1)).reshape(-1, n, 4)
    codes = [''.join(map(str, c)) for c in codes]
    with np.load(base.ROOT/f'e251/{cond}_{draw}.npz') as z:
        old = list(z['codes'])
        for c in set(old)&set(codes):
            np.testing.assert_allclose(m[codes.index(c)], z['metrics'][old.index(c)], rtol=0, atol=1e-7)
    np.savez_compressed(dest, codes=codes, metrics=m, day=np.repeat(days, 5))
    print(cond, draw, flush=True)


def report():
    rows = []
    for cond in CONDITIONS:
        draws = []
        thresholds = []
        for d in DRAWS:
            with np.load(OUT/f'category_{cond}_{d}.npz') as z:
                neutral, ref = reference(cond, d, z['day'][::5])
                draws.append(rules.relative(z['metrics'], neutral))
                thresholds.append(rules.relative(ref, neutral)[:, 0].mean()*.9)
                codes = list(z['codes'])
        means = np.stack(draws).mean((0, 2))
        for seed in range(16):
            for j, ck in enumerate((200, 220, 240)):
                c = ''.join(map(str, PROB[seed, j].argmax(1)))
                modes = [('greedy', means[codes.index(c)])]
                if ck == 240:
                    modes.append(('sampled', means[len(codes)+seed]))
                for mode, v in modes:
                    rows.append(dict(condition=cond, seed=seed, update=ck, mode=mode,
                                     **dict(zip(rules.COLS, v)),
                                     reach=bool(v[0]>=np.mean(thresholds) and v[1]<=.05),
                                     physical=bool(rules.physical(v))))
    pd.DataFrame(rows).to_csv(HERE/'category.csv', index=False)


if __name__ == '__main__':
    if sys.argv[1] == 'report':
        report()
    else:
        for condition in CONDITIONS:
            run(condition, int(sys.argv[1]))
