"""Fork two identical copies of the original neutral state in each stored GBM fit."""
import argparse
from copy import copy
import hashlib
from pathlib import Path
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1112'))
from paired_data import ROOT, SOURCE, T, evaluation

OUT = ROOT / 'e1113'
FITS = (0, 198, 1, 2, 3, 4, 5, 6)
CONDITIONS = ('held', 'dev_raw')


def load_dynamics(env, seed):
    folder = {0: ROOT / 'e139/main/prefix108/prepared', 198: ROOT / 'e198/prefix108'}.get(
        seed, ROOT / f'e1103/A_{seed}')
    path = folder / 'surrogate.pkl'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(ROOT / f'e1103/A_{seed}.npz') as archive:
        assert digest == archive['sha256'].item()
    wrapper = copy(env)
    wrapper.dyn = type(env.dyn)(path)
    evaluation.reuse_identical_predictions(wrapper)
    return wrapper.dyn, digest


def collect(seed, smoke):
    OUT.mkdir(exist_ok=True)
    _, _, env, floor = T.base.world('raw')
    dynamics, digest = load_dynamics(env, seed)
    evaluation.reuse_identical_predictions(env)
    feedback = joblib.load(ROOT / 'e225/feedback.joblib')
    for cond in CONDITIONS:
        with np.load(SOURCE / f'{cond}.npz') as archive:
            dates = archive['day'][:2] if smoke else archive['day']
            episodes = [(day, member) for day in dates for member in range(5)]
            n = len(episodes)
            obs = env.reset(episodes * 2)
            trace = np.zeros((n, 7, 95))
            for stage in range(7):
                start = 12 * stage
                assert start == env.t
                np.testing.assert_array_equal(obs[:n], archive['state'][:n,stage,:11])
                fork = copy(env)
                # step rebinds state, prev_air, prev_zone and time; x is read-only.
                fork.dyn = dynamics
                oldstate = env.state.copy()
                for t in range(start,95):
                    factor = np.repeat([.9,1.], n) if t < start+12 else 1.
                    _, values = T.p.advance(fork, feedback, factor, floor)
                    trace[:,stage,t] = values[:n,1] - values[n:,1]
                assert env.t == start
                np.testing.assert_array_equal(env.state, oldstate)
                for _ in range(12):
                    obs, _ = T.p.advance(env, feedback, 1., floor)
            local = np.stack([trace[:,j,12*j:12*j+12].mean(-1) for j in range(7)], axis=1)
            daily = 5 * trace.mean(-1)
            assert np.isfinite(trace).all()
            if seed == 0:
                for name, value in [('local',local),('daily',daily)]:
                    np.testing.assert_allclose(value,archive[name][:n],atol=1e-10,rtol=0)
            if seed == 198 and cond == 'dev_raw':
                with np.load(SOURCE/'dev_refit.npz') as old:
                    np.testing.assert_allclose(local[:,0],old['local'][:n,0],atol=1e-10,rtol=0)
                    np.testing.assert_allclose(daily[:,0],old['daily'][:n,0],atol=1e-10,rtol=0)
            if not smoke:
                path = OUT/f'{cond}_{seed}.part.npz'
                np.savez_compressed(path, day=dates, member=np.arange(5), trace=trace,
                                    local=local, daily=daily, sha256=digest)
                path.replace(OUT/f'{cond}_{seed}.npz')
            print(cond, seed, n, 'complete',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('seed',type=int,choices=FITS)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    collect(args.seed,args.smoke)
