"""Run one delayed-switch branch per world. The paired baseline was archived in e1258."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent / 'e1258'), str(here.parent / 'e1256')]
from paths import dates, env_for, experiment, mean_target, worlds
from probe import factory
from weighted import MeasurementPI, check_step

out = Path(os.environ.get('E1260_OUT', experiment.root / 'e1260'))


@torch.no_grad()
def run(world):
    check_step()
    experiment.initialize()
    days, _ = dates()
    env, obs = env_for(world, days)
    initial = obs.copy()
    controller = MeasurementPI(env, 3.2, 4000., 1600.)
    shield = experiment.ctl.brake(experiment.shield_model)
    steps = []
    for t in range(env.T):
        if t == 24:
            observed = obs.copy()
            controller.sp = mean_target
        command, _ = shield(obs, controller(obs), env)
        obs, _, _, done, info = env.step(command)
        steps.append(np.column_stack((info['air'], env.state[:, 0], env.state[:, 2:].max(1))))
    trace = np.stack(steps, axis=1)
    assert done and trace.shape == (565, 95, 3) and np.isfinite(trace).all()
    with np.load(experiment.root / 'e1258' / f'{world}_A.npz') as base:
        np.testing.assert_array_equal(base['day'], days)
        np.testing.assert_array_equal(initial, np.repeat(base['initial'], 5, axis=0))
        np.testing.assert_array_equal(trace[:, :24], base['trace'][:, :24])
    learned = experiment.policy
    frozen = factory('frozen', 0, experiment.prep, experiment.base.common.config(66))
    frozen.load(experiment.root / 'e172/main/frozen/seed_0/model_final')

    def embed(agent, obs):
        normalized = learned._t(learned.obs_normalizer(obs))
        return agent.fixed_encoder.zs(normalized).detach().cpu().numpy()

    features = dict(morning_learned=embed(learned, initial), now_raw=observed,
                    now_frozen=embed(frozen, observed), now_learned=embed(learned, observed))
    assert all(np.isfinite(x).all() for x in features.values())
    with (out / f'{world}.npz').open('xb') as stream:
        np.savez_compressed(stream, day=days, trace=trace, initial=initial, **features)
    print(world, trace.shape, flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 2:
        run(sys.argv[1])
    else:
        out.mkdir(parents=True, exist_ok=False)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda w: subprocess.run([sys.executable, __file__, w], check=True), worlds))
