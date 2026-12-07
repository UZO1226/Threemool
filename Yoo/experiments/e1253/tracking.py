"""Run a paired intervention on the previous airflow register of the velocity PI."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import csv
import os
import subprocess
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'e1252'))
from controllers import ABAC, daily_metrics, experiment

out = Path(os.environ.get('E1253_OUT', experiment.root / 'e1253'))


def run(world, arm):
    experiment.initialize()
    env = experiment.fast.BatchEnv({d:experiment.records[d] for d in experiment.dates},
                                   experiment.fast.FastDynamics(experiment.WORLDS[world]))
    obs = env.reset(list(product(experiment.dates, range(5))))
    pi = ABAC(env, 3.2, 4000., 1600.)
    shield = experiment.ctl.brake(experiment.shield_model)
    steps = []
    for _ in range(env.T):
        demand = pi(obs)
        applied, _ = shield(obs, demand, env)
        obs, _, _, done, info = env.step(applied)
        steps.append(np.column_stack([info['air'], env.state[:,0],
                                      env.state[:,2:].max(1), pi.air]))
        if arm == 'T':
            pi.air = info['air'].copy()
    trace = np.stack(steps, 1)
    assert done and trace.shape == (165,95,4) and np.isfinite(trace).all()
    with np.load(experiment.root / 'e1252' / f'{world}.npz') as old:
        np.testing.assert_array_equal(experiment.dates, old['day'])
        if arm == 'A':
            np.testing.assert_array_equal(trace[:,:,:3],old['A'])
        else:
            np.testing.assert_array_equal(trace[:,0,:3],old['A'][:,0])
    np.savez_compressed(out / f'{world}_{arm}.npz', trace=trace, day=experiment.dates)
    print(world,arm,'completed',flush=True)


def report():
    rows = []
    for world in experiment.WORLDS:
        m = {}
        corrections = {}
        for arm in ['T','A']:
            with np.load(out / f'{world}_{arm}.npz') as d:
                tr = d['trace']
                m[arm] = daily_metrics(tr)
                corrections[arm] = abs(tr[:,:,0]-tr[:,:,3]).sum(1).reshape(33,5).mean(1)/4
        with np.load(experiment.root / 'e1252' / f'{world}.npz') as d:
            for arm in ['B','Y']:
                m[arm] = daily_metrics(d[arm])
        for period, sl in [('early',slice(16)),('late',slice(16,None))]:
            corr_a = corrections['A'][sl].mean()
            corr_t = corrections['T'][sl].mean()
            for arm,ref in [('T','A'),('B','T'),('Y','T')]:
                a,b = m[arm][sl].mean(0),m[ref][sl].mean(0)
                saving=100*(1-a[0]/b[0])
                nh,do = a[1:]-b[1:]
                rows.append(dict(world=world,period=period,arm=arm,ref=ref,
                                 abs_correction_A=corr_a,abs_correction_T=corr_t,
                                 correction_reduction_pct=100*(1-corr_t/corr_a),
                                 air_saving_pct=saving,nh4_delta_min=nh,do_delta_min=do,
                                 passed=bool(saving>=1 and nh<=0 and do<=0)))
    with (out/'scores.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    if len(sys.argv)>1:
        run(*sys.argv[1:])
    else:
        out.mkdir(exist_ok=False,parents=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks=[pool.submit(subprocess.run,[sys.executable,__file__,world,arm],check=True)
                   for world,arm in product(experiment.WORLDS,['T','A'])]
            for task in tasks:
                task.result()
        report()
