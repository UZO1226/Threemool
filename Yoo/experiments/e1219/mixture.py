"""Fit fixed episode-level policy probabilities subject to two model worlds."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1218'))
from ensemble import ARMS, GROUPS, old, allowed_days, native

OUT = Path(os.environ.get('E1219_OUT',old.root/'e1219'))
TABLES = Path(os.environ.get('E1219_TABLES',HERE))
WORLDS = ('v11','past148')
FRONT, BACK = slice(0,16), slice(16,None)


def daily(values):
    rates,nh4,do = np.moveaxis(values,-1,0)
    episode = np.column_stack((rates.sum(-1)*.25,(nh4>4).sum(-1)*15,(do>2).sum(-1)*15))
    return episode.reshape(33,5,3).mean(1)


def inputs(group,arm,days):
    episodes = [(d,m) for d in days for m in range(5)]
    members,targets = [],[]
    for world in WORLDS:
        with np.load(old.root/f'e1218/{world}_{group}_{arm}.npz') as z:
            assert list(zip(z['day'],z['member']))==episodes
            np.testing.assert_equal(z['seeds'],GROUPS[group])
            targets.append(daily(z['values']))
        members.append([daily(native(arm,s,world,episodes)) for s in GROUPS[group]])
    return np.array(members),np.array(targets)


def matrix(members,ensemble,period,saving):
    target = ensemble[:,period].mean(axis=1)
    scale = np.column_stack((.01*target[:,0],np.full((len(target),2),15.)))
    target[:,0] *= 1-saving
    gaps = (members[:,:,period].mean(axis=2)-target[:,None,:])/scale[:,None,:]
    return gaps.transpose(0,2,1).reshape(-1,4)


def optimize(gaps):
    n,k = gaps.shape
    res = linprog([0.]*k+[1.],A_ub=np.column_stack((gaps,-np.ones(n))),b_ub=np.zeros(n),
                  A_eq=[[1.]*k+[0.]],b_eq=[1.],bounds=[(0,None)]*k+[(None,None)],method='highs')
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[:k],-res.ineqlin.marginals


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    days = allowed_days()
    assert len(days)==33 and days==sorted(set(days))
    rows,certs = [],[]
    for group,seeds in GROUPS.items():
        for arm in ARMS:
            members,ensemble = inputs(group,arm,days)
            np.savez_compressed(OUT/f'{group}_{arm}.npz',members=members,ensemble=ensemble,
                                seeds=seeds,days=days,worlds=WORLDS)
            for name,indices,fit,saving in [
                ('forward',[0,1],FRONT,.01),('uniform',[0,1],FRONT,.01),
                ('oracle_both',[0,1],BACK,.01),('oracle_match',[0,1],BACK,0.),
                ('oracle_v11',[0],BACK,.01),('oracle_past148',[1],BACK,.01)]:
                gaps = matrix(members[indices],ensemble[indices],fit,saving)
                if name=='uniform':
                    p = np.full(4,.25)
                else:
                    p,dual = optimize(gaps)
                    for world_idx,world in enumerate(indices):
                        for j,metric in enumerate(('air','nh4','do')):
                            certs.append([group,arm,name,WORLDS[world],metric,dual[3*world_idx+j]])
                worst_fit = max(gaps@p)
                for world in indices:
                    levels = members[world,:,BACK].mean(axis=1)
                    target = ensemble[world,BACK].mean(axis=0)
                    mix = p@levels
                    delta = mix-target
                    test_gap = matrix(members[[world]],ensemble[[world]],BACK,saving)@p
                    rows.append([group,arm,name,WORLDS[world],saving,*p,worst_fit,*mix,*delta,
                                 100*delta[0]/target[0],max(test_gap),max(test_gap)<=1e-8])
    results = pd.DataFrame(rows,columns='group arm method world saving p0 p1 p2 p3 fit_max mix_air mix_nh4 mix_do air_delta nh4_delta do_delta air_pct test_max passed'.split())
    results.to_csv(TABLES/'contrasts.csv',index=False)
    pd.DataFrame(certs,columns='group arm method world metric dual'.split()).to_csv(TABLES/'certificates.csv',index=False)
    print(results.query("arm=='full'")[['group','method','world','fit_max','air_pct','nh4_delta','do_delta','test_max','passed']].round(3).to_string(index=False))


if __name__=='__main__':
    main()
