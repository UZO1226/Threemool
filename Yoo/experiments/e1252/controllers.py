"""Evaluate three fixed controllers with an identical actuator and daily protocol."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import csv
import os
import subprocess
import sys

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'e1251'))
import branch as experiment
sys.path.insert(0, str(here.parents[2] / 'Park/code'))
from baselines_darrow import ABAC

out = Path(os.environ.get('E1252_OUT', experiment.root / 'e1252'))


@torch.no_grad()
def run_world(world):
    experiment.initialize()
    env = experiment.fast.BatchEnv({d: experiment.records[d] for d in experiment.dates},
                                   experiment.fast.FastDynamics(experiment.WORLDS[world]))
    episodes = list(product(experiment.dates, range(5)))
    archive = np.load(experiment.root / 'e1251' / f'{world}_0.npz')
    np.testing.assert_array_equal(archive['day'], experiment.dates)
    b = archive['paths'][archive['mapping'][np.arange(len(episodes)), archive['baseline']]]
    first = env.reset(episodes)
    proposals, choice = experiment.candidates(first)
    guard = experiment.ctl.brake(experiment.shield_model)
    action, _ = guard(first, proposals[np.arange(len(episodes)), choice], env)
    np.testing.assert_allclose((action+1)*4500, b[:,0,0], atol=1e-6, rtol=0)
    traces = {'B': b}
    for arm in ['A','Y']:
        obs = env.reset(episodes)
        controller = ABAC(env, 3.2, 4000., 1600.) if arm == 'A' else None
        guard = experiment.ctl.brake(experiment.shield_model)
        values = []
        for _ in range(env.T):
            proposed = controller(obs) if arm == 'A' else experiment.policy.act_det(obs)[:,0]
            executed, _ = guard(obs, proposed, env)
            obs, _, _, done, info = env.step(executed)
            values.append(np.column_stack([info['air'], env.state[:,0], env.state[:,2:].max(1)]))
        assert done
        traces[arm] = np.stack(values, axis=1)
        print(world,arm,'completed',flush=True)
    assert all(v.shape == (165,95,3) and np.isfinite(v).all() for v in traces.values())
    np.savez_compressed(out / f'{world}.npz', day=experiment.dates, **traces)


def daily_metrics(trace):
    air = trace[:,:,0].sum(1) * .25
    nh4 = (trace[:,:,1] > 4).sum(1) * 15
    do = (trace[:,:,2] > 2).sum(1) * 15
    return np.column_stack([air,nh4,do]).reshape(33,5,3).mean(1)


def report():
    rows = []
    for world in experiment.WORLDS:
        with np.load(out / f'{world}.npz') as data:
            for period, days in [('early',slice(0,16)),('late',slice(16,None))]:
                metrics = {a:daily_metrics(data[a])[days].mean(0) for a in ['A','Y','B']}
                for arm, ref in [('B','A'),('B','Y'),('Y','A')]:
                    a, b = metrics[arm], metrics[ref]
                    saved = 100 * (1-a[0]/b[0])
                    nh, do = a[1:] - b[1:]
                    rows.append(dict(world=world,period=period,arm=arm,ref=ref,
                                     ref_air=b[0],air=a[0],saved_pct=saved,ref_nh4=b[1],nh4=a[1],
                                     nh4_delta=nh,ref_do=b[2],do=a[2],do_delta=do,
                                     passed=bool(saved>=1 and nh<=0 and do<=0)))
    with (out / 'scores.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    if len(sys.argv) == 1:
        out.mkdir(parents=True,exist_ok=False)
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks=[pool.submit(subprocess.run,[sys.executable,__file__,w],check=True)
                   for w in experiment.WORLDS]
            for task in tasks:
                task.result()
        report()
    else:
        run_world(sys.argv[1])
