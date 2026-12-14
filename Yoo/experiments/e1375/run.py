"""Run the registered closed-loop comparison with date-disjoint air calibration."""
import argparse
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent / 'e155'), str(HERE.parent / 'e174'),
                str(ROOT / 'Lee/experiments/e83')]
# Load e155 explicitly because this file is also called run.py.
import importlib.util
spec = importlib.util.spec_from_file_location('experiment155', HERE.parent / 'e155/run.py')
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
from air_mixture import episode_schedule, select_endpoints
from leaf_table import LeafTable

FOLD = ref.RES / 'e139/main/prefix108'
PREP = FOLD / 'prepared'
OUT = Path(os.environ.get('E1375_OUT', ref.RES / 'e1375'))
STOP = ref.RES / 'yoo-fcsrl-review-loop/STOP'
OFFSETS = tuple(x / 10 for x in range(-4, 5))
CANDIDATES = ('abac_plain', *(f'fcsrl_{seed}' for seed in range(10, 15)))
G = {}


def ensure_running():
    if STOP.exists():
        raise RuntimeError('STOP')


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def setup():
    torch.set_num_threads(1)
    threadpool_limits(1)
    ref.base.DeviceConfig().select_device(-1)
    manifest = json.loads((PREP / 'manifest.json').read_text())
    assert manifest['train'][-1] == '2021-08-21'
    assert ref.sha(PREP / 'surrogate.pkl') == manifest['hashes']['surrogate.pkl']
    with np.load(ref.RES / 'e1287/inputs.npz') as z:
        dates = [str(d) for d in z['days'] if d in manifest['val']]
        assert dates == list(np.arange('2021-08-26', '2021-09-16', dtype='datetime64[D]').astype(str)) + list(
            np.arange('2021-09-23', '2021-10-01', dtype='datetime64[D]').astype(str))
        day_data = {}
        for day in dates:
            i = list(z['days']).index(day)
            zone = z['zone'][i]
            air = zone.sum(axis=1)
            assert air.min() > 1
            day_data[day] = dict(state=z['state'][i], exo=z['exo'][i], zone=zone, air=air, frac=zone/air[:, None])
    dyn = ref.DE.Dynamics(PREP / 'surrogate.pkl')
    for models in dyn.models:
        for i, model in enumerate(models):
            fast = LeafTable(model)
            x = np.random.default_rng(375).normal(size=(32, model.n_features_in_))
            np.testing.assert_array_equal(model.predict(x), fast.predict(x))
            models[i] = fast
    G.update(dates=dates, data=day_data, dyn=dyn)


@lru_cache(maxsize=5)
def policy(seed):
    agent = ref.base.common.make_agent('fcsrl', seed, PREP, ref.base.common.config(66))
    agent.load(FOLD / 'fcsrl' / f'seed_{seed}' / 'model_final')
    return agent


def run_controller(name, days, offset, dynamics=None):
    dyn = G['dyn'] if dynamics is None else dynamics
    env = ref.DE.BatchEnv(G['data'], dyn)
    brake = None if name == 'abac_plain' else ref.MinAirBrake(dyn, 3.5, 1, 'others', **ref.run_e38.BRAKE)
    if name.startswith('abac'):
        propose = ref.ABAC(env, *ref.ABAC_SET)
    else:
        agent = policy(int(name.split('_')[1]))
        def propose(obs):
            return agent.act_det(obs)[:, 0]
    def act(obs):
        ensure_running()
        return np.clip(propose(obs) + offset, -1, 1)
    summary, logs = ref.rollout_log(env, days, act, shield=brake)
    return summary, logs


def task(job):
    ensure_running()
    phase, name, label, lo, hi, weight = job
    path = OUT / phase / f'{name}_{label}.npz'
    if path.exists():
        return
    days = G['dates'][:12] if phase == 'cal' else G['dates'][12:]
    offsets = np.where(episode_schedule(5 * len(days), weight), hi, lo)
    _, logs = run_controller(name, days, offsets)
    tmp = path.with_suffix('.partial.npz')
    np.savez_compressed(tmp, **logs, offset=offsets)
    os.replace(tmp, path)
    print(phase, name, label, flush=True)


def label(k):
    return f'offset_{int(round(k*10)):+d}'


def mean_air(path):
    with np.load(path) as z:
        return float(z['air'].sum(axis=1).mean() * .25)


def lock_air():
    target = mean_air(OUT / 'cal/abac_shield_nominal.npz')
    controllers = {}
    for name in CANDIDATES:
        air = {k: mean_air(OUT / 'cal' / f'{name}_{label(k)}.npz') for k in OFFSETS}
        pair = select_endpoints(OFFSETS, air, target)
        nearest = min(OFFSETS, key=lambda k: (abs(air[k]-target), abs(k), k))
        controllers[name] = dict(grid=air, pair=pair, nearest=nearest)
    return dict(target=target, controllers=controllers)


def assess_jobs(lock):
    yield ('assessment', 'abac_shield', 'nominal', 0., 0., 0.)
    for name, cfg in lock['controllers'].items():
        pair = cfg['pair']
        single = {0., cfg['nearest']}
        if pair:
            lo, hi = pair['lower_offset'], pair['upper_offset']
            single.update((lo, hi))
            yield ('assessment', name, 'mixture', lo, hi, pair['upper_weight'])
        for k in sorted(single):
            yield ('assessment', name, label(k), k, k, 0.)


def main(workers):
    ensure_running()
    (OUT / 'cal').mkdir(parents=True, exist_ok=True)
    (OUT / 'assessment').mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'), initializer=setup) as pool:
        jobs = [('cal', 'abac_shield', 'nominal', 0., 0., 0.)]
        jobs += [('cal', name, label(k), k, k, 0.) for name in CANDIDATES for k in OFFSETS]
        list(pool.map(task, jobs))
        lock = lock_air()
        locked = OUT / 'air_lock.json'
        if locked.exists():
            assert json.loads(locked.read_text()) == json.loads(json.dumps(lock))
        else:
            write_json(locked, lock)
        ensure_running()
        list(pool.map(task, assess_jobs(lock)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        setup()
        raw = ref.DE.Dynamics(PREP / 'surrogate.pkl')
        days = G['dates'][:1]
        for name in ('abac_shield', 'fcsrl_10'):
            fast = run_controller(name, days, 0.)[1]
            slow = run_controller(name, days, 0., raw)[1]
            for key in ['air','nh4','do','used','v_nh4','v_do']:
                np.testing.assert_allclose(fast[key], slow[key], atol=1e-9, rtol=0.)
        print('Reference and fast Park filter and dynamics agree for a full calibration day, five members, two controllers.')
    else:
        main(args.workers)
