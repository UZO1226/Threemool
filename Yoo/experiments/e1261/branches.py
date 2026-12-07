"""Run both post-decision targets without the brake after the shared prefix."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'e1260'))
from simulate import MeasurementPI, check_step, dates, env_for, experiment, mean_target, worlds

out = Path(os.environ.get('E1261_OUT', experiment.root / 'e1261'))


@torch.no_grad()
def simulate(world):
    check_step()
    experiment.initialize()
    days, _ = dates()
    with np.load(experiment.root / 'e1260' / f'{world}.npz') as source:
        np.testing.assert_array_equal(days, source['day'])
        prefix = source['trace'][:, :24]
        expected = source['now_raw']
    results = {}
    for name, target in [('A', 3.2), ('H', mean_target)]:
        env, obs = env_for(world, days)
        pi = MeasurementPI(env, 3.2, 4000., 1600.)
        guard = experiment.ctl.brake(experiment.shield_model)
        trace = []
        for t in range(env.T):
            if t == 24:
                np.testing.assert_array_equal(obs, expected)
                np.testing.assert_array_equal(np.stack(trace, axis=1), prefix)
                pi.sp = target
            command = pi(obs)
            if t < 24:
                command, _ = guard(obs, command, env)
            obs, _, _, done, info = env.step(command)
            trace.append(np.column_stack((info['air'], env.state[:, 0], env.state[:, 2:].max(1))))
        values = np.stack(trace, axis=1)
        assert done and values.shape == (565, 95, 3) and np.isfinite(values).all()
        results[name] = values
    with (out / f'{world}.npz').open('xb') as stream:
        np.savez_compressed(stream, day=days, **results)
    print(world, 'both branches verified and saved', flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 2:
        simulate(sys.argv[1])
    else:
        out.mkdir(exist_ok=False, parents=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(subprocess.run, [sys.executable, __file__, world], check=True) for world in worlds]
            for job in jobs:
                job.result()
