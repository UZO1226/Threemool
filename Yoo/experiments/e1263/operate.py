"""Deploy one gate on each trajectory's current state, querying Park on selected rows only."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import pickle
import subprocess
import sys

import numpy as np
import torch

from gates import features, importance, load_encoders, methods
from teacher import MeasurementPI, _Rows, dates, env_for, experiment, out, worlds


@torch.no_grad()
def run(world,method):
    experiment.initialize()
    encoders = load_encoders() if method in ('frozen','learned') else {}
    with (out/'locked.pkl').open('rb') as f:
        model,cutoff = pickle.load(f)[method]
    days = dates()[0][23:]
    env,obs = env_for(world,days)
    pi = MeasurementPI(env,3.2,4000.,1600.)
    guard = experiment.ctl.brake(experiment.shield_model)
    assert guard.bias is None and guard.do_bias is None
    with np.load(out/f'{world}_teacher.npz') as z:
        np.testing.assert_array_equal(z['day'][23:],days)
        expected=z['obs'][23*5:,24]
    trace, calls, scores = [], [], []
    for t in range(env.T):
        prop=pi(obs)
        if t<24:
            action,_=guard(obs,prop,env)
        else:
            if t==24:
                np.testing.assert_array_equal(obs,expected)
            p=importance(model,features(obs,prop,method,encoders))
            ix=np.flatnonzero(p>=cutoff)
            action=prop.copy()
            if ix.size:
                action[ix],_=guard(obs[ix],prop[ix],_Rows(env,ix))
            calls.append(p>=cutoff)
            scores.append(p)
        obs,_,_,done,info=env.step(action)
        trace.append(np.column_stack((info['air'],env.state[:,0],env.state[:,2:].max(1))))
    tr=np.stack(trace,axis=1)
    with np.load(experiment.root/'e1258'/f'{world}_A.npz') as z:
        np.testing.assert_array_equal(tr[:,:24],z['trace'][23*5:,:24])
    assert done and np.isfinite(tr).all()
    with (out/f'{world}_{method}.npz').open('xb') as f:
        np.savez_compressed(f,day=days,trace=tr,called=np.stack(calls,axis=1),score=np.stack(scores,axis=1))
    print(world,method,'completed',flush=True)


if __name__=='__main__':
    if len(sys.argv)==3:
        run(*sys.argv[1:])
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs=[pool.submit(subprocess.run,[sys.executable,__file__,w,m],check=True) for w,m in product(worlds,methods)]
            for job in jobs:
                job.result()
