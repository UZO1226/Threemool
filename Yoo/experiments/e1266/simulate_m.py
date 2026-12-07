"""Cross the frozen M schedule with every fixed four-model committee."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'e1265'))
from members import MeasurementPI, check_step, dates, env_for, experiment, guard_view, worlds

out = Path(os.environ.get('E1266_OUT', experiment.root / 'e1266'))


@torch.no_grad()
def run(world, omit, smoke=False):
    assert world in worlds and omit in range(5)
    check_step()
    experiment.initialize()
    days = dates()[0][23:]
    env, obs = env_for(world, days)
    plant = np.tile(np.arange(5), len(days))
    np.testing.assert_array_equal(env.member, plant)
    pi = MeasurementPI(env, 3.2, 4000., 1600.)
    brake = experiment.ctl.brake(experiment.shield_model)
    assert brake.members == 'others' and brake.dyn.n_members == 5
    with np.load(experiment.root/'e1265'/f'{world}_omit{omit}.npz') as z:
        np.testing.assert_array_equal(z['day'], days)
        prefix = z['trace'][:, :24]
    values = []
    for t in range(2 if smoke else env.T):
        pi.sp = 3.35 if 24 <= t < 88 else 3.2
        action, _ = brake(obs, pi(obs), guard_view(env, omit))
        obs, _, _, done, info = env.step(action)
        values.append(np.column_stack((info['air'], env.state[:,0], env.state[:,2:].max(1), pi.air)))
    trace = np.stack(values, axis=1)
    count = min(24, trace.shape[1])
    np.testing.assert_array_equal(trace[:, :count], prefix[:, :count])
    if smoke:
        print('two real intervals match the archived prefix', flush=True)
        return
    assert done and trace.shape == (450,95,4) and np.isfinite(trace).all()
    with np.load(experiment.root/'e1264'/f'{world}_M.npz') as z:
        np.testing.assert_array_equal(z['day'], days)
        np.testing.assert_array_equal(trace[plant==omit,:,:3], z['trace'][plant==omit,:,:3])
    with (out/f'{world}_omit{omit}_M.npz').open('xb') as f:
        np.savez_compressed(f, day=days, plant=plant, excluded=omit, trace=trace)
    print(world, omit, 'complete', flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['smoke']:
        run('v11', 0, True)
    elif len(sys.argv) == 3:
        run(sys.argv[1], int(sys.argv[2]))
    else:
        out.mkdir(parents=True, exist_ok=False)
        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs = [pool.submit(subprocess.run, [sys.executable, __file__, w, str(j)], check=True)
                    for w, j in product(worlds, range(5))]
            for job in jobs:
                job.result()
