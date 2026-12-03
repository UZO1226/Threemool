"""Verify saved proposals with checkpoint calls and recompute within-day contrasts."""
import sys
import numpy as np
import pandas as pd
import torch
from proposals import HERE, OUT, TABLES, ROOT, ARMS, MASKS, WORLDS
sys.path.insert(0,str(HERE.parent/'e1212'))
from sensors import allowed_days, old, proposals as policy_commands, NH, OTHER


def verify():
    days = allowed_days()
    seeds = pd.read_csv(TABLES/'seeds.csv').set_index(['world','seed','arm','period','order'])
    gates = pd.read_csv(TABLES/'gate.csv').set_index(['arm','seed'])
    summaries = pd.read_csv(TABLES/'summary.csv').set_index(['order','arm','world','period'])
    with np.load(OUT/'variation.npz') as stored:
        values = stored['values']
        np.testing.assert_array_equal(days,stored['days'])
    passed = {}
    for w,world in enumerate(WORLDS):
        paths = [0,77,164]
        with np.load(ROOT/f'e1212/{world}_observations.npz') as source:
            sim,real = [source[k][paths] for k in ('sim','real')]
            np.testing.assert_array_equal(days,source['days'])
        inputs = np.stack([sim.copy(),sim.copy(),sim.copy(),real.copy()])
        inputs[1][...,NH] = real[...,NH]
        inputs[2][...,OTHER] = real[...,OTHER]
        for seed in range(8):
            with np.load(ROOT/f'e1212/{world}_{seed}.npz') as source:
                q = source['commands'].reshape(3,4,33,5,95)
            agents = [old.load(a,seed) for a in ARMS[:2]]
            for i,arm in enumerate(ARMS):
                guess = policy_commands(agents[i%2],inputs,prior=i==2)
                np.testing.assert_allclose(guess,q[i].reshape(4,165,95)[:,paths],atol=.05,rtol=0)
            for k,delta in [(1,q[...,1:]-q[...,:-1]),(2,q[...,2:]+q[...,:-2]-2*q[...,1:-1])]:
                mean_abs = abs(delta).sum(-1)/(95-k)
                np.testing.assert_allclose(values[w,seed,...,k-1],mean_abs,atol=1e-8)
                for a,arm in enumerate(ARMS):
                    for period,part in [('early',slice(16)),('late',slice(16,None))]:
                        means = mean_abs[a,:,part].mean(axis=(1,2))
                        gap = means[3]-means[0]
                        nh = (gap+means[1]-means[2])/2
                        row = seeds.loc[world,seed,arm,period,k]
                        np.testing.assert_allclose(row[['sim','measured','gap','nh4','other']],
                                                   [means[0],means[3],gap,nh,gap-nh],atol=1e-8)
                        if k==2:
                            passed.setdefault((arm,seed),[]).append((gap>0,nh>gap-nh))
    for index,conditions in passed.items():
        pos,nh = np.all(conditions,axis=0)
        np.testing.assert_array_equal(gates.loc[index],[pos,nh,pos and nh])
    recomputed = seeds.groupby(['order','arm','world','period']).mean()
    np.testing.assert_allclose(recomputed,summaries.loc[recomputed.index],atol=1e-8)
    print('All 16 command archives, both difference orders, every attribution, summary and 24 seed gates verified.')
    print('Checkpoint actions checked on 3 trajectories x 95 steps x 4 sensor inputs for each archive and arm.')


if __name__=='__main__':
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    verify()
