"""Collect older teacher trajectories using the frozen prefix-108 actor and brake."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e193'))
import simulate as park

choices=park.choices
ROOT=choices.ROOT


def simulate(env,episodes,policy,dyn):
    obs=env.reset(episodes)
    guard=park.brake(dyn)
    traces={k:[] for k in ('proposed_air','air','nh4','max_do','intervened')}
    for _ in range(env.T):
        proposal=policy.agent.act_det(obs)[:,0]
        action,used=guard(obs,proposal,env)
        obs,_,_,done,info=env.step(action)
        for k,v in zip(traces,(park.action_to_air(proposal),info['air'],env.state[:,0],env.state[:,2:].max(1),used)):
            traces[k].append(v.copy())
    assert done
    return dict(day=np.array([d for d,_ in episodes]),member=env.member.copy(),
                **{k:np.stack(v,axis=1) for k,v in traces.items()})


def run(out,seed,replay):
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    env,_,early,policy,_,_=choices.load(108,seed)
    _,prep=choices.folds.paths(ROOT/'e139/main',108)
    splits,_=choices.folds.load_days(prep/'data.pkl')
    dyn=choices.trial.fast.Dynamics(prep/'surrogate.pkl')
    for member in dyn.models:
        member[:]=[park.LeafTable(model) for model in member]
    if replay:
        result=simulate(env,early,policy,dyn)
        with np.load(ROOT/f'e201/raw/p108_s{seed}/shield_actor_1000.npz') as z:
            for k,v in result.items():np.testing.assert_array_equal(v,z[k])
        print('Replay matches all 40 days and seven arrays.',flush=True)
        return
    dates=splits['train']
    assert len(set(dates))==108 and max(dates)<min(early)[0]
    folder=out/f's{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    for start in range(0,len(dates),36):
        path=folder/f'days_{start:03d}.npz'
        if path.exists():
            continue
        episodes=choices.old.all_episodes(dates[start:start+36],5)
        data=simulate(env,episodes,policy,dyn)
        temp=path.with_suffix('.part.npz')
        np.savez_compressed(temp,**data)
        temp.replace(path)
        print(seed,start,len(episodes),'saved',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('seed',type=int,choices=range(10,15))
    parser.add_argument('--replay',action='store_true')
    a=parser.parse_args()
    run(a.out,a.seed,a.replay)
