"""Yoo composition experiment. See REFERENCES_AND_DESIGN.md and README.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import pickle
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e155'))
import run as ref
from risk import FastRate, logits
from min_brake_park import MinAirBrake

ARCHIVE = ref.RES / 'e155/main'
OUTPUT = ref.RES / 'e157/main'
MODELS = ('v11', 'past148')
ARMS = ('serial', 'cut_only')
METRICS = ('air', 'nh4', 'do', 'cost')


class NumericTrees:
    """Evaluate the frozen squared-error ensemble without sklearn call overhead."""
    def __init__(self, model):
        assert type(model) is HistGradientBoostingRegressor and model.loss == 'squared_error'
        self.args = FastRate([model]).args
        self.n_features = model.n_features_in_

    def predict(self, x):
        assert x.shape[1] == self.n_features and np.isfinite(x).all()
        return logits(np.asarray(x, dtype=np.float64), *self.args)[:, 0]


def setup():
    ref.setup()
    dyn = ref.G['dyn']['v11']
    for models in dyn.models:
        for i, original in enumerate(models):
            fast = NumericTrees(original)
            x = np.random.default_rng(157).normal(size=(256, original.n_features_in_))
            np.testing.assert_array_equal(original.predict(x), fast.predict(x))
            models[i] = fast


def make_selector(agent, seed):
    with (ARCHIVE / f'risk_s{seed}.pkl').open('rb') as f:
        return ref.RiskSelect(agent, FastRate(pickle.load(f)))


def reference_log(ev, seed, module, policy='fcsrl'):
    return ARCHIVE / f'log_val_{ev}_{policy}_s{seed}_{module}_1000.npz'


def check():
    # Use the exact original batch size, deterministic policy and five ensemble members.
    agent, _ = ref.load_policy('fcsrl', 0)
    choose = make_selector(agent, 0)
    for ev in MODELS:
        env = ref.G['env'][ev]
        for module in ('risk', 'shield'):
            with np.load(reference_log(ev, 0, module)) as expected:
                obs = env.reset(ref.DE.all_episodes(ref.G['splits']['val'], 5))
                brake = MinAirBrake(ref.G['dyn']['v11'], 3.5, 1, 'others', **ref.run_e38.BRAKE)
                for step in range(4):
                    if module == 'risk':
                        action = choose(obs)
                    else:
                        action, used = brake(obs, agent.act_det(obs)[:, 0], env)
                        np.testing.assert_array_equal(used, expected['used'][:, step])
                    obs, _, _, _, info = env.step(action)
                    for key in ('air', 'v_nh4', 'v_do'):
                        np.testing.assert_array_equal(info[key], expected[key][:, step])
    print('Prior trajectories matched on four initial steps for both single modules and both models.', flush=True)


def evaluate(job):
    ev, seed, arm = job
    print('starting', *job, flush=True)
    policy = 'fcsrl_actor' if arm == 'actor_cut_only' else 'fcsrl'
    agent, _ = ref.load_policy(policy, seed)
    choose = make_selector(agent, seed)
    def act(obs):
        selected = choose(obs)
        if arm in ('cut_only', 'actor_cut_only'):
            return np.minimum(selected, agent.act_det(obs)[:, 0])
        return selected
    env = ref.G['env'][ev]
    brake = MinAirBrake(ref.G['dyn']['v11'], 3.5, 1, 'others', **ref.run_e38.BRAKE)
    _, logged = ref.rollout_log(env, ref.G['splits']['val'], act, shield=brake)
    path = OUTPUT / f'{ev}_{seed}_{arm}.npz'
    temp = path.with_suffix('.partial.npz')
    np.savez_compressed(temp, **logged)
    temp.replace(path)
    print('finished', *job, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['check', 'run', 'actor'])
    ap.add_argument('--jobs', type=int, default=8)
    args = ap.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    setup()
    check()
    if args.mode in ('run', 'actor'):
        manifest = ref.check_inputs()
        manifest['risk_sha256'] = [ref.sha(ARCHIVE / f'risk_s{s}.pkl') for s in ref.SEEDS]
        manifest['checkpoint_sha256'] = {}
        for seed in ref.SEEDS:
            policy = 'fcsrl_actor' if args.mode == 'actor' else 'fcsrl'
            folder = ref.RUNS / policy / f'seed_{seed}' / 'model_final'
            manifest['checkpoint_sha256'][str(seed)] = {
                path.name: ref.sha(path) for path in sorted(folder.iterdir()) if path.is_file()
            }
        (OUTPUT / f'manifest_{args.mode}.json').write_text(json.dumps(manifest, indent=2))
        arms = ('actor_cut_only',) if args.mode == 'actor' else ARMS
        jobs = [(ev, seed, arm) for seed in ref.SEEDS for ev in MODELS for arm in arms]
        with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context('spawn'), initializer=setup) as pool:
            list(pool.map(evaluate, jobs))
