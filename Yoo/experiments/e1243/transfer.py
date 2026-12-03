"""Cross the two fixed command rules with each pair of observed simulator trajectories."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1242'))
from review_early import SOURCE, policies
from gated import old, allowed_days

OUT=Path(os.getenv('E1243_OUT',old.root/'e1243'))
ARMS=('air','always')
PERIODS={'early':SOURCE/'review_early','late':SOURCE}


def components(matrix):
    f00,f01=matrix[0]
    f10,f11=matrix[1]
    direct0=f10-f00
    direct1=f11-f01
    path0=f01-f00
    path1=f11-f10
    return np.stack((f11-f00,(direct0+direct1)/2,(path0+path1)/2,direct0,direct1,path0,path1))


@torch.no_grad()
def run(seed):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    agents=policies(seed)[:3]
    dates=allowed_days()
    _,data=old.load_development(None)
    for world,p in old.WORLDS.items():
        env=old.HistoryEnv({d:data[d] for d in dates},old.fast.FastDynamics(p/'surrogate.pkl'))
        for period,folder in PERIODS.items():
            with np.load(folder/f'{world}_{seed}.npz') as z:
                vals=z['values'][:3]
                days=z['day']
                members=z['member']
            episodes=list(zip(days,members))
            expected=dates[:16] if period=='early' else dates[16:]
            assert episodes==[(d,m) for d in expected for m in range(5)]
            # Command, trajectory, episode, time. Only paired comparisons against the original.
            commands=np.empty((2,2,2,len(days),env.T))
            for j,path in enumerate(vals):
                obs=env.reset(episodes)
                for t in range(env.T):
                    for i,policy in enumerate(agents):
                        if i and j and i!=j:
                            continue
                        action=4500*(1+policy.act_det(obs)[:,0].astype(float))
                        if i==j:
                            np.testing.assert_allclose(action,path[:,t,0],atol=.06,rtol=0)
                        if i==j==0:
                            commands[:,0,0,:,t]=action
                        else:
                            commands[max(i,j)-1,int(i>0),int(j>0),:,t]=action
                    obs,_,_,done,_=env.step(path[:,t,0]/4500-1)
                    np.testing.assert_allclose(env.state[:,0],path[:,t,1],rtol=0,atol=1e-8)
                    np.testing.assert_allclose(env.state[:,2:].max(1),path[:,t,2],rtol=0,atol=1e-8)
                assert done
            assert np.isfinite(commands).all()
            old.put(OUT/f'{world}_{period}_{seed}.npz',dict(commands=commands,day=days,member=members,arms=ARMS))
    print('completed',seed,flush=True)


def summarize():
    names=['total','policy','path','policy_original_state','policy_updated_state','path_original_rule','path_updated_rule']
    rows=[]
    for s in range(8):
        for w in old.WORLDS:
            for period in PERIODS:
                with np.load(OUT/f'{w}_{period}_{s}.npz') as z:
                    for i,arm in enumerate(ARMS):
                        daily=components(z['commands'][i]).sum(-1)/4
                        rows.append([s,w,arm,period,*daily.mean(1)])
    frame=pd.DataFrame(rows,columns=['seed','world','arm','period',*names])
    frame.to_csv(OUT/'periods.csv',index=False)
    table=frame.set_index(['seed','world','arm','period'])
    gap=table.xs('late',level='period')-table.xs('early',level='period')
    gap['passed']=(gap.total>0)&(gap.path>gap.policy)
    gap.to_csv(OUT/'gaps.csv')
    print(gap.groupby(['world','arm']).agg({'total':'mean','policy':'mean','path':'mean','passed':'sum'}))
    print(gap.groupby(['arm','seed']).passed.all().groupby('arm').sum())


if __name__=='__main__':
    a=components(np.array([[1.,4.],[3.,8.]]))
    np.testing.assert_equal(a,[7,3,4,2,4,3,5])
    OUT.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run,range(8)))
    summarize()
