"""Simulate the two fixed operating points on strictly earlier, allowed dates."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import json
import os
import subprocess
import sys

import numpy as np
import torch

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'e1252'))
from controllers import ABAC, experiment

out=Path(os.getenv('E1258_OUT',experiment.root/'e1258'))
worlds=tuple(experiment.WORLDS)
mean_target=3.2+(3.5-3.2)*44/95


def dates():
    split=json.loads((here.parent/'e30/data_manifest.json').read_text())['splits']
    all_days=split['train']
    banned=set(split['val']+split['test'])
    for start in (21,49,77,105,133,161):
        banned.update(all_days[start:start+7])
    fit=[d for d in all_days[:148] if d not in banned]
    evaluation=[d for d in all_days[148:188] if d not in banned]
    assert len(fit)==113 and len(evaluation)==33 and max(fit)<min(evaluation)
    assert not (banned & set(fit+evaluation))
    return fit,evaluation


def env_for(world,days):
    env=experiment.fast.BatchEnv({d:experiment.records[d] for d in days},
                                 experiment.fast.FastDynamics(experiment.WORLDS[world]))
    obs=env.reset(list(product(days,range(5))))
    return env,obs


def per_day(trace):
    air=trace[:,:,0].sum(1)*.25
    nh=(trace[:,:,1]>4).sum(1)*15
    do=(trace[:,:,2]>2).sum(1)*15
    return np.column_stack((air,nh,do)).reshape(-1,5,3).mean(1)


@torch.no_grad()
def simulate(world,arm):
    experiment.initialize()
    train,_=dates()
    env,obs=env_for(world,train)
    initial=obs.copy()
    controller=ABAC(env,3.2 if arm=='A' else mean_target,4000.,1600.)
    shield=experiment.ctl.brake(experiment.shield_model)
    trace=[]
    for _ in range(env.T):
        command,_=shield(obs,controller(obs),env)
        obs,_,_,done,info=env.step(command)
        trace.append(np.column_stack((info['air'],env.state[:,0],env.state[:,2:].max(1))))
    values=np.stack(trace,axis=1)
    assert done and values.shape==(565,95,3) and np.isfinite(values).all()
    np.testing.assert_array_equal(initial,np.repeat(initial[::5],5,axis=0))
    np.savez_compressed(out/f'{world}_{arm}.npz',day=train,trace=values,initial=initial[::5])
    print(world,arm,'complete',flush=True)


if __name__=='__main__':
    if len(sys.argv)>1:
        simulate(*sys.argv[1:])
    else:
        dates()
        out.mkdir(exist_ok=False,parents=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs=[pool.submit(subprocess.run,[sys.executable,__file__,w,a],check=True)
                  for w,a in product(worlds,'AM')]
            for job in jobs:
                job.result()
