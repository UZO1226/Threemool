"""Reconstruct target exposure, discordant transitions and leave-one-date effects."""
from pathlib import Path
import numpy as np
root=Path('/home/jio/fcsrl_src/results')
for world in ('v11','past148'):
    def read(exp,name):
        with np.load(root/exp/f'{world}_{name}.npz') as z:
            return z['trace']
    a=read('e1274','full5_track')
    m=read('e1274','full5_M_track')
    def day_minutes(tr,k,limit):
        return (tr[:,:,k]>limit).reshape(-1,5,95).sum((1,2))*3
    cost=day_minutes(m,1,4)-day_minutes(a,1,4)
    print(world,'M-A NH4 first/second',cost[:45].mean(),cost[45:].mean())
    ref=a[225:]
    rule='past148' if world=='v11' else 'v11'
    s=read('e1279','always_S')
    for arm in ('P','v11','past148','always_S'):
        tr=read('e1275','reachable')[225:] if arm=='P' else read('e1279',arm)
        print(arm,'strict target %',100*tr[:,24:88,6].mean(),'same as S %',100*(tr[:,:,:7]==s[:,:,:7]).all((1,2)).mean())
        if arm==rule:
            with np.load(root/'e1279'/f'{world}_{arm}.npz') as z:
                dates=z['days']
            for k,lim in [(1,4),(2,2)]:
                observed=tr[:,:,k]>lim
                base=ref[:,:,k]>lim
                delta=day_minutes(tr,k,lim)-day_minutes(ref,k,lim)
                omit=(delta.sum()-delta)/44
                print(k,'new/removed',sum((observed&~base).ravel()),sum((base&~observed).ravel()),
                      'omit range',omit.min(),omit.max(),'w/o Sep 29',delta[dates!='2021-09-29'].mean())
