"""Compare one four-step pulse at a causal alarm, at a reference onset, or at a control time."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'e1265'))
from members import MeasurementPI, dates, env_for, experiment, guard_view, worlds

out = Path(os.environ.get('E1269_OUT', experiment.root / 'e1269'))
arms = ('reference', 'oracle', 'trend', 'shift')


def alarm(now, past):
    return (now <= 4) & (now + 4 * (now - past) > 4)


def first_alarm(history):
    alarms = alarm(history[:,12:88], history[:,11:87])
    return np.where(alarms.any(1), 12 + alarms.argmax(1), -1)


def shift_starts(starts, blocks):
    matrix = starts.reshape(-1,5)
    shifted = matrix.copy()
    for block in np.unique(blocks):
        selected = blocks == block
        shifted[selected] = np.roll(matrix[selected], 1, axis=0)
        np.testing.assert_array_equal(np.sort(shifted[selected],axis=0), np.sort(matrix[selected],axis=0))
    return shifted.ravel()


@torch.no_grad()
def run(world, arm, smoke=False):
    experiment.initialize()
    days = dates()[0][23:]
    with np.load(experiment.root/'e1260/locked.npz') as archive:
        np.testing.assert_array_equal(archive['days'][23:], days)
        blocks = archive['blocks'][23:]
    with np.load(experiment.root/'e1268'/f'{world}.npz') as archive:
        np.testing.assert_array_equal(archive['day'],days)
        initial = archive['initial']
        ref, opened = archive['trace'][[0,2]]
        event = archive['event']
    history = np.column_stack((initial,ref[:,:-1,1])).astype(np.float32).astype(float)
    starts = first_alarm(history)
    onset = np.where(event < 0, -1, event-3)
    schedules = {'reference': np.full_like(event,-1), 'trend': starts,
                 'oracle': onset, 'shift': shift_starts(starts,blocks)}
    if smoke:
        days = days[:2]
    env, obs = env_for(world, days)
    controller = MeasurementPI(env,3.2,4000.,1600.)
    guard = experiment.ctl.brake(experiment.shield_model)
    n = len(obs)
    planned = schedules[arm][:n]
    triggered = np.full(n,-1,dtype=int)
    trace = np.empty((n,95,3))
    past = obs[:,0].astype(float)
    for t in range(env.T):
        now = obs[:,0].astype(float)
        if arm == 'trend' and 12 <= t <= 87:
            triggered[(triggered<0) & alarm(now,past)] = t
        elif arm != 'trend':
            triggered[planned==t] = t
        pulse = (triggered>=0) & (t < triggered+4)
        past = now
        controller.sp = 3.35 if 24 <= t < 88 else 3.2
        command, _ = guard(obs,controller(obs),guard_view(env,-1))
        command[pulse] = 1.
        obs, _, _, done, info = env.step(command)
        trace[:,t] = np.column_stack((info['air'],env.state[:,0],env.state[:,2:].max(1)))
        untouched = triggered<0
        np.testing.assert_array_equal(trace[untouched,t],ref[:n,t][untouched])
        np.testing.assert_array_equal(info['air'][pulse],np.full(pulse.sum(),9000.))
        if arm == 'oracle':
            np.testing.assert_array_equal(trace[pulse,t],opened[:n,t][pulse])
    assert done and np.isfinite(trace).all()
    np.testing.assert_array_equal(triggered,planned)
    if not smoke:
        with (out/f'{world}_{arm}.npz').open('xb') as stream:
            np.savez_compressed(stream,day=days,start=triggered,trace=trace)
    print(world,arm,n,'completed',flush=True)


if __name__ == '__main__':
    if sys.argv[1:]==['smoke']:
        synthetic = np.full((4,95),3.)
        synthetic[np.arange(4),[11,12,87,88]] = 3.5
        np.testing.assert_array_equal(first_alarm(synthetic),[-1,12,87,-1])
        run('v11','trend',True)
    elif len(sys.argv)==3:
        run(*sys.argv[1:])
    else:
        out.mkdir(parents=True,exist_ok=False)
        with ThreadPoolExecutor(4) as pool:
            jobs=[pool.submit(subprocess.run,[sys.executable,__file__,w,a],check=True)
                  for w,a in product(worlds,arms)]
            for job in jobs:
                job.result()
