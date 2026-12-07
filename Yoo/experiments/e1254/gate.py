"""Compare actor and fixed reductions as alternatives to the same feedback proposal."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import csv
import os
import subprocess
import sys

import numpy as np
import torch

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'e1252'))
from controllers import ABAC, daily_metrics, experiment

out=Path(os.environ.get('E1254_OUT',experiment.root/'e1254'))


@torch.no_grad()
def evaluate(world,arm):
    experiment.initialize()
    env=experiment.fast.BatchEnv({d:experiment.records[d] for d in experiment.dates},
                                 experiment.fast.FastDynamics(experiment.WORLDS[world]))
    obs=env.reset(list(product(experiment.dates,range(5))))
    control=ABAC(env,3.2,4000.,1600.)
    shield=experiment.ctl.brake(experiment.shield_model)
    values=[]
    for _ in range(env.T):
        base=control(obs)
        lower=np.maximum(-1.,base-.25)
        candidate=lower if arm=='P' else np.clip(experiment.policy.act_det(obs)[:,0],lower,base)
        available=candidate<base
        if arm=='F':
            accepted=available
        else:
            features=np.column_stack((np.tile(obs,(2,1)),np.concatenate([base,candidate])))
            baseline_risk,candidate_risk=np.split(experiment.risk.predict(features),2)
            assert baseline_risk.shape==(len(obs),2) and np.isfinite(candidate_risk).all()
            accepted=available & np.all(candidate_risk<=baseline_risk,axis=1)
        proposed=np.where(accepted,candidate,base)
        action,_=shield(obs,proposed,env)
        obs,_,_,done,info=env.step(action)
        values.append(np.column_stack([info['air'],env.state[:,0],env.state[:,2:].max(1),
                                       base,candidate,accepted,action]))
    trace=np.stack(values,axis=1)
    assert done and trace.shape==(165,95,7) and np.isfinite(trace).all()
    np.savez_compressed(out/f'{world}_{arm}.npz',day=experiment.dates,trace=trace)
    print(world,arm,'completed',flush=True)


def report():
    rows=[]
    for world in experiment.WORLDS:
        with np.load(experiment.root/'e1252'/f'{world}.npz') as data:
            metrics={'A':daily_metrics(data['A'])}
            dates=data['day']
        counts={}
        for arm in 'FGP':
            with np.load(out/f'{world}_{arm}.npz') as data:
                np.testing.assert_array_equal(dates,data['day'])
                trace=data['trace']
                metrics[arm]=daily_metrics(trace)
                avail=trace[:,:,4]<trace[:,:,3]
                counts[arm]=np.stack([avail,trace[:,:,5]],-1).reshape(33,5,95,2).sum(axis=(1,2))
        for period,s in [('early',slice(16)),('late',slice(16,None))]:
            for x,b in [('G','A'),('F','A'),('P','A'),('G','F'),('G','P')]:
                a,ref=metrics[x][s].mean(0),metrics[b][s].mean(0)
                saved=100*(1-a[0]/ref[0])
                nh,do=a[1:]-ref[1:]
                avail,used=counts[x][s].sum(0)
                rows.append(dict(world=world,period=period,arm=x,ref=b,available=int(avail),
                                 accepted=int(used),saved_pct=saved,nh4_min=nh,do_min=do,
                                 passed=bool(saved>=1 and nh<=0 and do<=0)))
    with (out/'scores.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__=='__main__':
    if len(sys.argv)>1:
        evaluate(*sys.argv[1:])
    else:
        out.mkdir(exist_ok=False,parents=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            tasks=[pool.submit(subprocess.run,[sys.executable,__file__,w,a],check=True)
                   for w,a in product(experiment.WORLDS,'FGP')]
            for task in tasks:
                task.result()
        report()
