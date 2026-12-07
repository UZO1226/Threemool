"""Record causal teacher labels at fixed feedback states and reproduce the archived trajectories."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/'e1262'))
from directional import MeasurementPI, action_to_air, check_step, dates, env_for, experiment, worlds
from min_brake_park import _Rows

out = Path(os.environ.get('E1263_OUT', experiment.root/'e1263'))


@torch.no_grad()
def run(world):
    experiment.initialize()
    check_step()
    days, _ = dates()
    env, obs = env_for(world, days)
    pi = MeasurementPI(env, 3.2, 4000., 1600.)
    guard = experiment.ctl.brake(experiment.shield_model)
    subset_guard = experiment.ctl.brake(experiment.shield_model)
    assert guard.bias is None and guard.do_bias is None
    with np.load(experiment.root/'e1258'/f'{world}_A.npz') as base:
        np.testing.assert_array_equal(base['day'],days)
        reference = base['trace']
    inputs, props, actions = [], [], []
    for t in range(env.T):
        prop = pi(obs)
        act, _ = guard(obs,prop,env)
        if t == 24:
            ix = np.arange(0,len(obs),3)
            sub, _ = subset_guard(obs[ix],prop[ix],_Rows(env,ix))
            np.testing.assert_array_equal(sub,act[ix])
        inputs.append(obs.copy())
        props.append(prop.copy())
        actions.append(act.copy())
        obs, _, _, done, info = env.step(act)
        measured = np.column_stack((info['air'],env.state[:,0],env.state[:,2:].max(1)))
        np.testing.assert_array_equal(measured,reference[:,t])
    assert done
    with (out/f'{world}_teacher.npz').open('xb') as f:
        np.savez_compressed(f,day=days,obs=np.stack(inputs,axis=1),proposal=np.stack(props,axis=1),
                            teacher=np.stack(actions,axis=1))
    print(world,'teacher matched for all 95 steps',flush=True)


if __name__=='__main__':
    if len(sys.argv)==2:
        run(sys.argv[1])
    else:
        out.mkdir(exist_ok=False,parents=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(subprocess.run,[sys.executable,__file__,w],check=True) for w in worlds]
            for job in jobs:
                job.result()
