"""Simulate NH4 threshold rules around the frozen FCSRL actor."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e144'))
import choices


def command(actor, nh, threshold, magnitude, two_sided):
    offset = np.where(nh >= threshold, magnitude, 0.)
    if two_sided:
        offset = np.where(nh <= 2., -magnitude, offset)
    return np.clip(actor + offset, -1., 1.)


def replay(root, prefix, seed, world):
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    env, _, episodes, policy, _, _ = choices.load(prefix, seed)
    if world == 'refit':
        env.dyn = choices.trial.fast.FastDynamics(root/f'e198/prefix{prefix}/surrogate.pkl')
    cell = Path(world)/f'p{prefix}_s{seed}'
    dest = root/'e211'/cell
    dest.mkdir(parents=True,exist_ok=True)
    np.testing.assert_array_equal(command(np.array([-.95,0.,.99]),np.array([2.,3.49,3.5]),3.5,.125,True),
                                  [-1.,0.,1.])
    for threshold, magnitude, two_sided in [(3.,0.,False)] + [
            (t,m,b) for t in (3.,3.5,4.) for m in (.125,.25) for b in (False,True)]:
        path = dest/f'rule_{int(threshold*10)}_{int(magnitude*1000)}_{int(two_sided)}.npz'
        if magnitude and path.exists():
            continue
        obs = env.reset(episodes)
        traces = {k:[] for k in ('before','actor','action','air','nh4','max_do')}
        for _ in range(95):
            before = obs[:,0].copy()
            actor = policy.agent.act_det(obs)[:,0]
            action = command(actor, before, threshold, magnitude, two_sided)
            obs, _, _, done, info = env.step(action)
            for k, v in zip(traces, (before, actor, action, info['air'], env.state[:,0], env.state[:,2:].max(1))):
                traces[k].append(v.copy())
        assert done
        record = {k:np.stack(v,axis=1) for k,v in traces.items()}
        record.update(day=np.array([d for d,_ in episodes]),member=env.member)
        if not magnitude:
            with np.load(root/'e199'/cell/'actor_1000.npz') as old:
                for k in old.files:
                    np.testing.assert_array_equal(record[k],old[k])
        else:
            tmp = path.with_suffix('.part.npz')
            np.savez_compressed(tmp,**record)
            tmp.replace(path)
    print(prefix,seed,world,'anchor identical, 12 rules complete',flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('prefix',type=int)
    p.add_argument('seed',type=int)
    p.add_argument('world',choices=('raw','refit'))
    a=p.parse_args()
    replay(a.root,a.prefix,a.seed,a.world)
