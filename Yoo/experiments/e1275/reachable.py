"""Roll out online target switches and an exposure-matched timing control."""
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'e1274'))
import factorial as base

root = base.experiment.root
out = Path(os.environ.get('E1275_OUT', root/'e1275'))
arms = ('reachable', 'one', 'shift')


def gate(now, past, air, limits, arm):
    horizon = np.maximum(1, np.ceil((limits[1]-air)/limits[2])) if arm == 'reachable' else 1
    return now + horizon * np.maximum(now-past, 0) >= 4


@torch.no_grad()
def simulate(world, arm, days, limits, planned=None):
    env, obs = base.env_for(world, days)
    controller = base.MeasurementPI(env, 3.2, 4000., 1600.)
    shield = base.experiment.ctl.brake(base.experiment.shield_model)
    last = before = None
    past = obs[:, 0].astype(float)
    history = []
    for t in range(env.T):
        now = obs[:, 0].astype(float)
        restore = np.zeros(len(now), dtype=bool)
        if 24 <= t < 88:
            if arm == 'shift':
                restore = planned[:, t]
            elif arm in ('reachable', 'one'):
                restore = gate(now, past, last, limits, arm)
            controller.sp = 3.2 if arm == 'A' else np.where(restore, 3.2, 3.35)
        else:
            controller.sp = 3.2
        proposal = controller(obs)
        request, _ = shield(obs, proposal, base.guard_view(env, -1))
        cmd = (np.clip(request.astype(float), -1, 1)+1)*4500
        applied = base.apply_limits(cmd, limits, last, before)
        internal = controller.air.copy()
        controller.air = base.corrected(internal, applied, cmd)
        before, last, past = last, applied, now
        obs = base.advance(env, applied)
        history.append(np.column_stack((applied, env.state[:,0], env.state[:,2:].max(1),
                                        cmd, internal, controller.air, restore)))
    return np.stack(history, axis=1)


def run(world, smoke=False):
    base.experiment.initialize()
    dates = base.dates()[0]
    days = dates[23:24] if smoke else dates[23:]
    limits = base.bounds(np.stack([base.experiment.records[d]['zone'].sum(1) for d in dates[:23]]))
    if smoke:
        for arm, old in [('A','full5'),('M','full5_M')]:
            tr = simulate(world, arm, days, limits)
            with np.load(root/'e1274'/f'{world}_{old}_track.npz') as z:
                np.testing.assert_array_equal(tr[:,:,:6], z['trace'][:5])
    for arm in arms:
        tr = simulate(world, arm, days, limits, planned if arm == 'shift' else None)
        assert np.isfinite(tr).all()
        if arm == 'reachable':
            planned = np.zeros(tr.shape[:2], dtype=bool)
            planned[:,24:88] = np.roll(tr[:,24:88,6], 32, axis=1)
        if arm == 'shift':
            np.testing.assert_array_equal(tr[:,:,6], planned)
        if not smoke:
            with (out/f'{world}_{arm}.npz').open('xb') as f:
                np.savez_compressed(f, day=days, limits=limits, trace=tr)
        print(world, arm, len(days), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['smoke']:
        lim = [0, 8000, 1400]
        np.testing.assert_array_equal(gate(np.array([3.6,3.6,4]),np.array([3.45,3.45,4.1]),
                                           np.array([2500,7900,7900]),lim,'reachable'),[True,False,True])
        run('v11', True)
    elif len(sys.argv) == 2:
        run(sys.argv[1])
    else:
        out.mkdir(exist_ok=False)
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(subprocess.run,[sys.executable,__file__,w], check=True) for w in base.worlds]
            for job in jobs:
                job.result()
