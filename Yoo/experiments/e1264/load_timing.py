"""Allocate equal target exposure across two hours in a closed-loop simulation."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import subprocess
import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/'e1260'))
from simulate import MeasurementPI, check_step, dates, env_for, experiment, worlds
from timing import first_hour

out = Path(os.environ.get('E1264_OUT', experiment.root/'e1264'))
arms = ('trend', 'clock', 'G', 'oracle', 'reverse', 'M')
starts = range(24, 88, 8)


def load_series(record):
    exo = record['exo']
    return exo[:, 0] * exo[:, 4] / 1000  # kg N/h


def first_heavier(series):
    assert series.shape[-1] == 8
    return series[..., :4].mean(-1) >= series[..., 4:].mean(-1)


def check():
    check_step()
    np.testing.assert_array_equal(first_heavier(np.array([range(8),range(7,-1,-1),[1]*8])),[False,True,True])


@torch.no_grad()
def run(world,arm):
    check()
    experiment.initialize()
    all_days = dates()[0]
    fit, days = all_days[:23],all_days[23:]
    reference_load = np.stack([load_series(experiment.records[d]) for d in fit])
    clock = [first_heavier(reference_load[:,t:t+8]).mean()>=.5 for t in starts]
    load = np.stack([load_series(experiment.records[d]) for d in days])
    env,obs = env_for(world,days)
    pi = MeasurementPI(env,3.2,4000.,1600.)
    guard = experiment.ctl.brake(experiment.shield_model)
    trace=[]
    for t in range(env.T):
        if t in starts and arm!='M':
            if arm=='G':
                strict_first = ~first_hour('G',pi,obs)
            else:
                if arm=='trend':
                    daily_choice=first_heavier(load[:,t-8:t])
                elif arm=='clock':
                    daily_choice=np.full(len(days),clock[(t-24)//8])
                else:
                    daily_choice=first_heavier(load[:,t:t+8])
                    if arm=='reverse':
                        daily_choice=~daily_choice
                strict_first=np.repeat(daily_choice,5)
        if t<24 or t>=88:
            pi.sp=3.2
        elif arm=='M':
            pi.sp=3.35
        else:
            strict = strict_first if (t-24)%8<4 else ~strict_first
            pi.sp=np.where(strict,3.2,3.5)
        action,_=guard(obs,pi(obs),env)
        obs,_,_,done,info=env.step(action)
        trace.append(np.column_stack((info['air'],env.state[:,0],env.state[:,2:].max(1),
                                      np.broadcast_to(pi.sp,env.state[:,0].shape))))
    values=np.stack(trace,axis=1)
    assert done and values.shape==(450,95,4) and np.isfinite(values).all()
    with np.load(experiment.root/'e1258'/f'{world}_A.npz') as base:
        np.testing.assert_array_equal(days,base['day'][23:])
        np.testing.assert_array_equal(values[:,:24,:3],base['trace'][115:,:24])
    pairs=values[:,24:88,3].reshape(450,8,8)
    np.testing.assert_allclose(pairs.mean(-1),3.35,atol=1e-12,rtol=0)
    if arm!='M':
        assert ((pairs==3.2).sum(-1)==4).all()
    with (out/f'{world}_{arm}.npz').open('xb') as f:
        np.savez_compressed(f,day=days,trace=values,load=load,clock=clock)
    print(world,arm,'complete',flush=True)


if __name__=='__main__':
    if len(sys.argv)==3:
        run(*sys.argv[1:])
    else:
        check()
        out.mkdir(parents=True,exist_ok=False)
        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs=[pool.submit(subprocess.run,[sys.executable,__file__,w,a],check=True) for w,a in product(worlds,arms)]
            for job in jobs:
                job.result()
