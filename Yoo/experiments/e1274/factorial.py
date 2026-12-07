"""Run the missing actuator-factor cells and the PI correction under all limits."""
import os
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from itertools import product
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'e1273'))
from constrained import MeasurementPI, advance, apply_limits, bounds, dates, env_for, experiment, guard_view, worlds

out=Path(os.getenv('E1274_OUT',experiment.root/'e1274'))
controls=('full5_M','full5','linked_A')
new_modes=('cap','rate','track')


def corrected(proposal,applied,command):
    return np.clip(proposal+(applied-command),0,9000)


@torch.no_grad()
def run(world,control,mode,smoke=False):
    experiment.initialize()
    cal,days=dates()[0][:23],dates()[0][23:]
    limits=bounds(np.stack([experiment.records[d]['zone'].sum(1) for d in cal]))
    with np.load(experiment.root/'e1273'/f'{world}_{control}.npz') as z:
        np.testing.assert_array_equal(limits,z['limits'])
        np.testing.assert_array_equal(days,z['days'])
        if smoke:
            old=z['trace'][2,:5]
    if mode=='rate':
        limits[1]=9000
    if smoke:
        days=days[:1]
    env,obs=env_for(world,days)
    pi=MeasurementPI(env,3.2,4000.,1600.)
    guard=experiment.ctl.brake(experiment.shield_model)
    prev=prior=None
    trace=[]
    for t in range(env.T):
        pi.sp=3.35 if control=='full5_M' and 24<=t<88 else 3.2
        action=pi(obs)
        proposal=pi.air.copy()
        view=env if control=='linked_A' else guard_view(env,-1)
        req,_=guard(obs,action,view)
        cmd=(np.clip(req.astype(float),-1,1)+1)*4500
        if mode=='cap':
            applied=np.clip(cmd,*limits[:2])
        else:
            applied=apply_limits(cmd,limits,prev,prior)
        prior,prev=prev,applied
        if mode=='track':
            pi.air=corrected(proposal,applied,cmd)
        obs=advance(env,applied)
        trace.append(np.column_stack((applied,env.state[:,0],env.state[:,2:].max(1),cmd,proposal,pi.air)))
    trace=np.stack(trace,axis=1)
    assert np.isfinite(trace).all()
    if smoke:
        for path,ref in zip(trace,old):
            changed=np.flatnonzero(path[:,4]!=path[:,5])
            stop=changed[0]+1 if len(changed) else len(path)
            np.testing.assert_array_equal(path[:stop,:4],ref[:stop])
        print('first-day tracked prefix equals stored bounded operation',flush=True)
    else:
        with (out/f'{world}_{control}_{mode}.npz').open('xb') as f:
            np.savez_compressed(f,day=days,limits=limits,trace=trace)
        print(world,control,mode,len(days),'complete',flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['smoke']:
        np.testing.assert_array_equal(corrected(np.array([200,8900,5000]),np.array([1000,8000,1500]),np.array([2000,7000,1500])),[0,9000,5000])
        lim=np.array([1500,8000,2000,1000,500,700])
        np.testing.assert_array_equal(apply_limits(np.array([0,9000]),lim,np.array([6000,5000]),np.array([3500,7000])),[5500,5700])
        run('v11','full5_M','track',True)
    elif len(sys.argv)==4:
        run(*sys.argv[1:])
    else:
        out.mkdir(parents=True,exist_ok=False)
        with ThreadPoolExecutor(max_workers=12) as pool:
            jobs=[pool.submit(subprocess.run,[sys.executable,__file__,*args],check=True)
                  for args in product(worlds,controls,new_modes)]
            for job in jobs:
                job.result()
