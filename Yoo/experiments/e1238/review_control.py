"""Audit the reviewer's archived fourth arm against the registered trajectories."""
from itertools import product
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from delay import HERE, OUT, old, allowed_days


@torch.no_grad()
def main(folder):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days=allowed_days()
    episodes=list(product(days,range(5)))
    _, records=old.load_development(None)
    rows=[]
    for world,model in old.WORLDS.items():
        env=old.HistoryEnv({d:records[d] for d in days},old.fast.Dynamics(model/'surrogate.pkl'))
        for seed in range(8):
            with np.load(folder/f'{world}_{seed}.npz') as z:
                assert list(zip(z['day'],z['member']))==episodes
                v=z['values']
            with np.load(OUT/f'{world}_{seed}.npz') as z:
                assert list(zip(z['day'],z['member']))==episodes
                raw=z['values']
            assert v.shape==(4,165,95,5)
            close=(abs(v[:3,:,:,0]-raw[:,:,:,0]).max(2)<=.01).sum()
            air=v[:,:,:,0].sum(2).mean(1)*.25
            nh=(v[:,:,:,1]>4).sum(2).mean(1)*15
            do=(v[:,:,:,2]>2).sum(2).mean(1)*15
            original_air=raw[:,:,:,0].sum(2).mean(1)*.25
            original_nh=(raw[:,:,:,1]>4).sum(2).mean(1)*15
            mae=np.abs(raw[:,:,:,3]-raw[:,:,:,4]).mean((1,2))
            late=raw[:,80:,:,0].sum(2).mean(1)
            rows.append([world,seed,close,100*(air[3]/air[1]-1),nh[3]-nh[1],100*(air[2]/air[3]-1),
                         nh[2]-nh[3],do[2]-do[3],air[2]<=.99*air[3] and nh[2]<=nh[3] and do[2]<=do[3],
                         mae[1]/mae[2], *(100*(original_air[1:]/original_air[0]-1)),
                         *(original_nh[1:]-original_nh[0]),late[2]>late[1]])
            sample=[0,-1]
            obs=env.reset([episodes[i] for i in sample])
            history=[obs[:,0].clip(0,10) for _ in range(4)]
            agent=old.load('full',seed)
            for t in range(95):
                sensed=obs[:,0].clip(0,10)
                held=history[-1]
                obs[:,0]=held
                obs[:,11]=held-history[-2]
                obs[:,12]=held-history[0]
                np.testing.assert_allclose(v[3,sample,t,3:],np.column_stack([sensed,held]),atol=1e-6,rtol=0)
                air_sample=v[3,sample,t,0]
                np.testing.assert_allclose(4500*(1+agent.act_det(obs)[:,0].astype(float)),air_sample,atol=.05,rtol=0)
                history=[*history[1:],sensed]
                obs,_,_,done,_=env.step(air_sample/4500-1)
                np.testing.assert_allclose(v[3,sample,t,1],env.state[:,0],atol=1e-8,rtol=0)
                np.testing.assert_allclose(v[3,sample,t,2],env.state[:,2:].max(1),atol=1e-8,rtol=0)
            assert done
    df=pd.DataFrame(rows,columns='world seed close fourth_hold_air fourth_hold_nh trend_fourth_air trend_fourth_nh trend_fourth_do passed mae_ratio hold_fresh_air trend_fresh_air hold_fresh_nh trend_fresh_nh late_air_increase'.split())
    df.to_csv(HERE/'review_control.csv',index=False)
    print(df.groupby('world').mean().round(3).T)
    print(df.groupby('world')[['close','passed','late_air_increase']].sum())


if __name__=='__main__':
    main(Path(sys.argv[1]))
