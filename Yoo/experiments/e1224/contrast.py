"""Replay original and paired-day total aeration, scoring between-day contrasts."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1207'))
from replay import allowed_days, old

OUT = Path(os.getenv('E1224_OUT',old.root/'e1224'))
TABLES = Path(os.getenv('E1224_TABLES',HERE))


def adjacent(days):
    selected = []
    i = 0
    while i+1 < len(days):
        if np.datetime64(days[i+1])-np.datetime64(days[i]) == np.timedelta64(1,'D'):
            selected.extend(days[i:i+2])
            i += 2
        else:
            i += 1
    return selected


def run(world,folder,days,records):
    episodes = [(d,m) for d in days for m in range(5)]
    env = old.fast.BatchEnv({d:records[d] for d in days},old.fast.FastDynamics(folder/'surrogate.pkl'))
    env.reset(episodes*2)
    totals = np.stack([records[d]['air'][:95].clip(0,9000) for d in days])
    paired = totals.reshape(-1,2,95)[:,::-1].reshape(-1,95)
    schedules = np.repeat(np.stack([totals,paired]),5,axis=1)
    paths = np.empty((2,len(days),5,95,3))
    for t in range(env.T):
        action = schedules[:,:,t].reshape(-1)/4500-1
        _,_,_,done,info = env.step(action)
        vals = np.column_stack([info['air'],env.state[:,0],env.state[:,2:].max(1)])
        paths[:,:,:,t] = vals.reshape(2,len(days),5,3)
    assert done and env.T==95 and np.isfinite(paths).all()
    np.testing.assert_allclose(paths[0,:,:, :,0].sum(0),paths[1,:,:,:,0].sum(0),atol=1e-8,rtol=0)
    with np.load(old.root/f'e1210/{world}_0.npz') as z:
        idx = [list(z['days']).index(d) for d in days]
        np.testing.assert_allclose(paths[0],z['values'][6].reshape(-1,5,95,5)[idx,:,:,:3],atol=1e-8,rtol=0)
    np.savez_compressed(OUT/f'{world}.npz',days=days,paths=paths)
    model = (paths[:,:,:,:,1:] > [4,2]).sum(3).mean(2)*15
    states = np.stack([records[d]['state'][1:] for d in days])
    observed = np.stack([states[:,:,0]>4,states[:,:,2:].max(2)>2],axis=-1).sum(1)*15
    rows=[]
    for i in range(0,len(days),2):
        for j,metric in enumerate(['nh4','do']):
            truth=observed[i+1,j]-observed[i,j]
            own,swapped=model[:,i+1,j]-model[:,i,j]
            rows.append(dict(world=world,first=days[i],second=days[i+1],metric=metric,
                             observed=truth,own=own,swapped=swapped,
                             mean_abs_air_gap=np.abs(totals[i+1]-totals[i]).mean()))
    return rows


def summary(table):
    rows=[]
    for (world,metric), group in table.groupby(['world','metric']):
        err=(group.own-group.observed).abs()
        for name,prediction in [('swapped',group.swapped),('zero',0.)]:
            alt=(prediction-group.observed).abs()
            diff=err-alt
            rows.append(dict(world=world,metric=metric,reference=name,pairs=len(group),
                             own_mae=err.mean(),reference_mae=alt.mean(),difference=diff.mean(),
                             wins=(diff<0).sum(),ties=(diff==0).sum(),losses=(diff>0).sum(),
                             passes=diff.mean()<0))
    return pd.DataFrame(rows)


if __name__=='__main__':
    assert adjacent(['2021-01-01','2021-01-03','2021-01-04','2021-01-05'])==['2021-01-03','2021-01-04']
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    days=adjacent(allowed_days())
    _,records=old.load_development(None)
    rows=[row for world,folder in old.WORLDS.items() for row in run(world,folder,days,records)]
    table=pd.DataFrame(rows)
    table.to_csv(TABLES/'pairs.csv',index=False)
    result=summary(table)
    result.to_csv(TABLES/'scores.csv',index=False)
    print(result.to_string(index=False))
    print('unpaired',sorted(set(allowed_days())-set(days)))
