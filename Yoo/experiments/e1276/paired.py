"""Branch from the archived alarm trajectory without changing its state or PI history."""
from copy import copy
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import os
import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'e1275'))
from reachable import base, gate, root
out = Path(os.environ.get('E1276_OUT',root/'e1276'))


def branch(parent, original, rows, start, limits, shield):
    # Both halves share member, initial state, external inputs and physical history.
    idx = np.tile(rows,2)
    env = copy(parent)
    env.x = {key:value[idx] for key,value in parent.x.items()}
    for name in ('member','state','prev_zone','prev_air'):
        setattr(env,name,getattr(parent,name)[idx].copy())
    env.episodes = [parent.episodes[i] for i in idx]
    obs = env.obs()
    size = len(rows)
    prior = original[idx,start-2,0].copy()
    last = original[idx,start-1,0].copy()
    previous_n = original[idx,start-2,1].astype(np.float32).astype(float)
    prev_restored = original[idx,start-1,6].astype(bool)
    prev_target = np.where((start>24) & ~prev_restored,3.35,3.2)
    pi = base.MeasurementPI(env,3.2,4000.,1600.)
    pi.air = original[idx,start-1,5].copy()
    pi.e = previous_n-prev_target
    pi.previous_target = prev_target
    path = []
    for k in range(4):
        now = obs[:,0].astype(float)
        inside = 24 <= env.t < 88
        restore = gate(now,previous_n,last,limits,'reachable') & inside
        restore[size:] = False
        pi.sp = np.where(inside & ~restore,3.35,3.2)
        proposal = pi(obs)
        req,_ = shield(obs,proposal,base.guard_view(env,-1))
        cmd = (np.clip(req.astype(float),-1,1)+1)*4500
        applied = base.apply_limits(cmd,limits,last,prior)
        raw = pi.air.copy()
        pi.air = base.corrected(raw,applied,cmd)
        if k==0:
            np.testing.assert_array_equal(obs[:size],obs[size:])
            assert restore[:size].all() and not restore[size:].any()
            actor = base.experiment.policy.act_det(obs[:size])[:,0]
            features = np.column_stack((obs,applied/4500-1))
            costs = base.experiment.risk.predict(features)
            assert np.isfinite(costs).all() and np.isfinite(actor).all()
            scores = np.column_stack((actor,costs[:size],costs[size:]))
        prior,last,previous_n = last,applied,now
        obs = base.advance(env,applied)
        path.append(np.column_stack((applied,env.state[:,0],env.state[:,2:].max(1),cmd,raw,pi.air,restore)))
    paths = np.stack(path,axis=1).reshape(2,size,4,7)
    np.testing.assert_array_equal(paths[0],original[rows,start:start+4])
    assert np.isfinite(paths).all()
    return paths,scores


@torch.no_grad()
def run(world, smoke=False):
    base.experiment.initialize()
    with np.load(root/'e1275'/f'{world}_reachable.npz') as z:
        days,original,limits = z['day'],z['trace'],z['limits']
    np.testing.assert_array_equal(days,base.dates()[0][23:])
    if smoke:
        days,original = days[:3],original[:15]
    env,obs = base.env_for(world,days)
    shield = base.experiment.ctl.brake(base.experiment.shield_model)
    assert shield.bias is None and shield.do_bias is None
    trajectories, decisions, keys = [],[],[]
    for t in range(88):
        if t>=24:
            rows = np.flatnonzero((obs[:,0]<4)&original[:,t,6].astype(bool))
            if len(rows):
                paths,scores = branch(env,original,rows,t,limits,shield)
                trajectories.append(paths)
                decisions.append(scores)
                keys.extend((int(i),t) for i in rows)
        obs = base.advance(env,original[:,t,0])
        np.testing.assert_array_equal(env.state[:,0],original[:,t,1])
        np.testing.assert_array_equal(env.state[:,2:].max(1),original[:,t,2])
    paths = np.concatenate(trajectories,axis=1)
    keys = np.array(keys)
    assert len(keys)==len(set(map(tuple,keys)))
    if not smoke:
        with (out/f'{world}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,keys=keys,paths=paths,scores=np.concatenate(decisions))
    print(world,len(keys),'alarm windows, each reference trajectory exact',flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['smoke']:
        run('v11',True)
    elif len(sys.argv)==2:
        run(sys.argv[1])
    else:
        out.mkdir(exist_ok=False)
        with ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(subprocess.run,[sys.executable,__file__,w],check=True) for w in base.worlds]
            for job in jobs:
                job.result()
