"""Compare causal settings schedules with equal nominal ammonia target exposure."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from itertools import product
from pathlib import Path
import csv
import os
import subprocess
import sys

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'e1252'))
from controllers import ABAC, daily_metrics, experiment

LOW, HIGH = 3.2, 3.5
MEAN = LOW + (HIGH-LOW)*44/95
ARMS = ('G', 'Y', 'E', 'L', 'M')
out = Path(os.environ.get('E1255_OUT', experiment.root / 'e1255'))


def first_hour(arm, controller, obs):
    if arm in ('E','L'):
        return np.full(len(obs), arm == 'E')
    preview = []
    for target in (LOW, HIGH):
        probe = copy(controller)
        probe.sp = target
        preview.append(probe(obs))
    low, high = preview
    smaller = (high < low) & (experiment.policy.act_det(obs)[:,0] < low)
    if arm == 'Y':
        return smaller
    features = np.column_stack((np.tile(obs, (2,1)), np.concatenate([low,high])))
    risk_low, risk_high = np.split(experiment.risk.predict(features), 2)
    assert np.isfinite(risk_low).all() and np.isfinite(risk_high).all()
    return smaller & np.all(risk_high <= risk_low, axis=1)


@torch.no_grad()
def run(world, arm, control_type=ABAC, destination=out):
    experiment.initialize()
    env = experiment.fast.BatchEnv({d:experiment.records[d] for d in experiment.dates},
                                   experiment.fast.FastDynamics(experiment.WORLDS[world]))
    obs = env.reset(list(product(experiment.dates, range(5))))
    pi = control_type(env, LOW, 4000., 1600.)
    shield = experiment.ctl.brake(experiment.shield_model)
    steps = []
    for t in range(env.T):
        if arm == 'M':
            pi.sp = MEAN
        elif t >= 88:
            pi.sp = LOW
        else:
            if t % 8 == 0:
                early = first_hour(arm, pi, obs)
            pi.sp = np.where(early if t%8<4 else ~early, HIGH, LOW)
        proposed = pi(obs)
        action, _ = shield(obs, proposed, env)
        obs, _, _, done, info = env.step(action)
        steps.append(np.column_stack([info['air'], env.state[:,0], env.state[:,2:].max(1),
                                      pi.air, np.broadcast_to(pi.sp, pi.air.shape)]))
    trace = np.stack(steps, axis=1)
    assert done and trace.shape == (165,95,5) and np.isfinite(trace).all()
    np.testing.assert_allclose(trace[:,:,4].mean(1), MEAN, atol=1e-12,rtol=0)
    np.savez_compressed(destination / f'{world}_{arm}.npz',day=experiment.dates,trace=trace)
    print(world,arm,'complete',flush=True)


def report():
    rows = []
    for world in experiment.WORLDS:
        with np.load(experiment.root/'e1252'/f'{world}.npz') as old:
            metrics={'A':daily_metrics(old['A'])}
            dates=old['day']
        for arm in ARMS:
            with np.load(out/f'{world}_{arm}.npz') as d:
                np.testing.assert_array_equal(d['day'],dates)
                metrics[arm]=daily_metrics(d['trace'])
        for period,s in [('early',slice(16)),('late',slice(16,None))]:
            for arm,ref in [(a,'A') for a in ARMS]+[('G',a) for a in ('E','L','M','Y')]:
                a,b=metrics[arm][s].mean(0),metrics[ref][s].mean(0)
                saved=100*(1-a[0]/b[0])
                nh,do=a[1:]-b[1:]
                rows.append(dict(world=world,period=period,arm=arm,ref=ref,air_m3=a[0],
                                 ref_air_m3=b[0],saved_pct=saved,nh4_min=a[1],do_min=a[2],
                                 nh4_delta=nh,do_delta=do,passed=bool(saved>=1 and nh<=0 and do<=0)))
    with (out/'scores.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    if len(sys.argv)>1:
        run(*sys.argv[1:])
    else:
        out.mkdir(parents=True,exist_ok=False)
        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs=[pool.submit(subprocess.run,[sys.executable,__file__,w,a],check=True)
                  for w,a in product(experiment.WORLDS,ARMS)]
            for job in jobs:
                job.result()
        report()
