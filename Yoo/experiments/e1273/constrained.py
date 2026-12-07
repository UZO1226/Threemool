"""Apply the same empirical flow limits after each controller, then advance the plant."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import subprocess

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'e1271'))
from matched import advance, dates, experiment, guard_view, MeasurementPI, worlds
from members import env_for

out = Path(os.environ.get('E1273_OUT', experiment.root/'e1273'))
controls = ('none','full5','full5_M','linked_A')
modes = ('free','floor','bounded')


def bounds(air):
    changes = np.diff(air)
    cap_peak = (air[:,1:-1]-np.maximum(air[:,:-2],air[:,2:])).max()
    cap_valley = (np.minimum(air[:,:-2],air[:,2:])-air[:,1:-1]).max()
    return np.array([air.min(),air.max(),changes.max(),-changes.min(),cap_peak,cap_valley])


def apply_limits(command, limits, last=None, before=None):
    floor, ceiling, up, down, peak, valley = limits
    lo, hi = floor, ceiling
    if last is not None:
        lo = np.maximum(lo, last-down)
        hi = np.minimum(hi, last+up)
        if before is not None:
            lo = np.where(last-before>peak+1e-9,np.maximum(lo,last-peak),lo)
            hi = np.where(before-last>valley+1e-9,np.minimum(hi,last+valley),hi)
    assert np.all(lo<=hi)
    return np.clip(command,lo,hi)


def old_trace(world, control):
    if control=='linked_A':
        with np.load(experiment.root/'e1258'/f'{world}_A.npz') as z:
            return z['day'][23:], z['trace'][115:,:,:3]
    with np.load(experiment.root/'e1265'/f'{world}_{control}.npz') as z:
        return z['day'], z['trace'][:,:,:3]


@torch.no_grad()
def simulate(world, control, smoke):
    experiment.initialize()
    all_days = dates()[0]
    calibration = np.stack([experiment.records[d]['zone'].sum(1) for d in all_days[:23]])
    limits = bounds(calibration)
    days = all_days[23:]
    archived_days, archived = old_trace(world,control)
    np.testing.assert_array_equal(archived_days,days)
    if smoke:
        days = days[:1]
    size = len(days)*5
    env, obs = env_for(world,days*len(modes))
    pi = MeasurementPI(env,3.2,4000.,1600.)
    guard = experiment.ctl.brake(experiment.shield_model)
    last, before = None,None
    traces = []
    for t in range(env.T):
        pi.sp = 3.35 if control=='full5_M' and 24<=t<88 else 3.2
        action = pi(obs)
        if control!='none':
            view = env if control=='linked_A' else guard_view(env,-1)
            action,_ = guard(obs,action,view)
        commands = ((np.clip(action.astype(float),-1,1)+1)*4500).reshape(3,size)
        free, floor, bounded = commands
        applied = np.stack([free,np.maximum(floor,limits[0]),apply_limits(bounded,limits,last,before)])
        before,last = last,applied[2].copy()
        obs = advance(env,applied.ravel())
        trace = np.column_stack((applied.ravel(),env.state[:,0],env.state[:,2:].max(1),commands.ravel()))
        traces.append(trace.reshape(3,size,4))
    paths = np.stack(traces,axis=2)
    assert np.isfinite(paths).all()
    np.testing.assert_array_equal(paths[0,:,:,:3],archived[:size])
    measured = bounds(paths[2,:,:,0])
    assert measured[0]>=limits[0]-1e-8 and (measured[1:]<=limits[1:]+1e-8).all()
    assert paths[1,:,:,0].min()>=limits[0]
    if not smoke:
        with (out/f'{world}_{control}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,cal_days=all_days[:23],limits=limits,modes=modes,trace=paths)
    print(world,control,len(days),'days, free trace matches, all limits hold',flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['smoke']:
        limit=np.array([1000,8000,2000,2300,500,600])
        np.testing.assert_array_equal(apply_limits(np.array([0,9000]),limit,
                                     np.array([6000,3000]),np.array([4000,5000])),[5500,3600])
        simulate('v11','full5_M',True)
    elif len(sys.argv)==3:
        simulate(sys.argv[1],sys.argv[2],False)
    else:
        out.mkdir(parents=True,exist_ok=False)
        with ThreadPoolExecutor(8) as pool:
            jobs=[pool.submit(subprocess.run,[sys.executable,__file__,w,c],check=True) for w,c in product(worlds,controls)]
            for job in jobs:
                job.result()
