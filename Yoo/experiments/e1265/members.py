"""Drive the simulated plant and the brake with separate member assignments."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'e1260'))
from simulate import MeasurementPI, check_step, dates, env_for, experiment, worlds

out = Path(os.environ.get('E1265_OUT', experiment.root / 'e1265'))
arms = ('none', 'full5', 'full5_M', *(f'omit{i}' for i in range(5)))


def guard_view(env, excluded):
    # A sentinel outside 0..4 makes both original exclusion masks retain all five.
    return SimpleNamespace(t=env.t, member=np.full(len(env.prev_zone), excluded, dtype=int),
                           prev_zone=env.prev_zone, x={k:env.x[k] for k in ('exo','frac')})


@torch.no_grad()
def run(world, arm):
    assert world in worlds and arm in arms
    check_step()
    experiment.initialize()
    days=dates()[0][23:]
    env, obs=env_for(world,days)
    pi=MeasurementPI(env,3.2,4000.,1600.)
    guard=experiment.ctl.brake(experiment.shield_model)
    assert guard.dyn.n_members==5 and guard.members=='others' and guard.bias is None and guard.do_bias is None
    plant=np.tile(np.arange(5),len(days))
    np.testing.assert_array_equal(env.member,plant)
    excluded=int(arm[-1]) if arm.startswith('omit') else -1
    with np.load(experiment.root/'e1258'/f'{world}_A.npz') as ref:
        np.testing.assert_array_equal(ref['day'][23:],days)
        ref_trace=ref['trace'][115:]
    values=[]
    for t in range(env.T):
        pi.sp=3.35 if arm=='full5_M' and 24<=t<88 else 3.2
        proposal=pi(obs)
        if arm=='none':
            action=proposal
        else:
            view=guard_view(env,excluded)
            if t==0:
                # Changing only the wrapper's input plant ID cannot change its recommendation.
                fake=SimpleNamespace(t=env.t,x=env.x,prev_zone=env.prev_zone,member=(plant+1)%5)
                test_guard=experiment.ctl.brake(experiment.shield_model)
                expected,_=test_guard(obs,proposal,guard_view(fake,excluded))
            action,_=guard(obs,proposal,view)
            if t==0:
                np.testing.assert_array_equal(action,expected)
        obs,_,_,done,info=env.step(action)
        values.append(np.column_stack((info['air'],env.state[:,0],env.state[:,2:].max(1),pi.air)))
    tr=np.stack(values,axis=1)
    assert done and tr.shape==(450,95,4) and np.isfinite(tr).all()
    np.testing.assert_array_equal(env.member,plant)
    if excluded>=0:
        np.testing.assert_array_equal(tr[plant==excluded,:,:3],ref_trace[plant==excluded])
    with (out/f'{world}_{arm}.npz').open('xb') as f:
        np.savez_compressed(f,day=days,plant=plant,excluded=excluded,trace=tr)
    print(world,arm,'complete',flush=True)

if __name__=='__main__':
    if len(sys.argv)==3:
        run(*sys.argv[1:])
    else:
        check_step()
        out.mkdir(exist_ok=False,parents=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs=[pool.submit(subprocess.run,[sys.executable,__file__,w,a],check=True) for w,a in product(worlds,arms)]
            for job in jobs:
                job.result()
