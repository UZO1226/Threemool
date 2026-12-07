"""Keep only signed Park corrections after a shared 24-step full-brake prefix."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'e1261'))
from branches import MeasurementPI, check_step, dates, env_for, experiment, worlds
from min_brake_park import action_to_air

out = Path(os.environ.get('E1262_OUT', experiment.root / 'e1262'))
modes = ('up', 'down')


def project(proposed, recommended, mode):
    return np.maximum(proposed, recommended) if mode == 'up' else np.minimum(proposed, recommended)


@torch.no_grad()
def run(world, mode):
    assert world in worlds and mode in modes
    check_step()
    np.testing.assert_array_equal(project([0, 0, 0], [-1, 0, 1], mode),
                                  [0, 0, 1] if mode == 'up' else [-1, 0, 0])
    experiment.initialize()
    days, _ = dates()
    env, obs = env_for(world, days)
    pi = MeasurementPI(env, 3.2, 4000., 1600.)
    guard = experiment.ctl.brake(experiment.shield_model)
    assert guard.bias is None and guard.do_bias is None
    with np.load(experiment.root/'e1258'/f'{world}_A.npz') as z:
        np.testing.assert_array_equal(days, z['day'])
        first = z['trace'][:, :25]
    with np.load(experiment.root/'e1261'/f'{world}.npz') as z:
        np.testing.assert_array_equal(days, z['day'])
        unguarded = z['A'][:, 24, 0]
    trace = []
    for t in range(env.T):
        proposed = pi(obs)
        recommended, _ = guard(obs, proposed, env)
        if t == 24:
            np.testing.assert_array_equal(np.stack(trace, axis=1)[:, :, :3], first[:, :24])
            np.testing.assert_array_equal(action_to_air(proposed), unguarded)
            np.testing.assert_array_equal(action_to_air(recommended), first[:, 24, 0])
        command = recommended if t < 24 else project(proposed, recommended, mode)
        obs, _, _, done, info = env.step(command)
        trace.append(np.column_stack((info['air'], env.state[:, 0], env.state[:, 2:].max(1),
                                      action_to_air(proposed), action_to_air(recommended))))
    values = np.stack(trace, axis=1)
    assert done and values.shape == (565, 95, 5) and np.isfinite(values).all()
    with (out/f'{world}_{mode}.npz').open('xb') as f:
        np.savez_compressed(f, day=days, trace=values)
    print(world, mode, 'complete', flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 3:
        run(*sys.argv[1:])
    else:
        out.mkdir(parents=True, exist_ok=False)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(subprocess.run, [sys.executable, __file__, w, m], check=True)
                       for w, m in product(worlds, modes)]
            for future in futures:
                future.result()
