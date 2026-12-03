"""Replay the four frozen updates on their fit dates and check the peer's contrasts."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gated import ARMS, HERE, allowed_days, old

SOURCE=old.root/'e1242'
EARLY=Path(os.environ.get('E1242_EARLY',SOURCE/'review_early'))


def policies(seed):
    with np.load(SOURCE/f'update_{seed}.npz') as z:
        steps=z['steps']
    agents=[]
    for step in steps:
        agent=old.load('full',seed)
        layer=agent.pi[-1]
        delta=torch.as_tensor(step).to(layer.weight)
        with torch.no_grad():
            layer.weight.add_(delta[:-1].reshape_as(layer.weight))
            layer.bias.add_(delta[-1])
        agents.append(agent)
    return agents


def replay(seed):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days=allowed_days()[:16]
    _,raw=old.load_development(None)
    agents=policies(seed)
    for w,p in old.WORLDS.items():
        env=old.HistoryEnv({d:raw[d] for d in days},old.fast.FastDynamics(p/'surrogate.pkl'))
        vals=[]
        for a in agents:
            v=old.rollout(env,days,a)
            vals.append(np.stack([v[k] for k in ('air','nh4','do')],axis=-1))
        old.put(EARLY/f'{w}_{seed}.npz',dict(values=vals,arms=ARMS,day=v['day'],member=v['member']))
    print(seed,flush=True)


def report():
    rows=[]
    for seed in range(8):
        with np.load(SOURCE/f'update_{seed}.npz') as z:
            g=z['half'].mean(0)
            steps=z['steps']
        for w in old.WORLDS:
            for period,folder in [('early',EARLY),('late',SOURCE)]:
                with np.load(folder/f'{w}_{seed}.npz') as z:
                    v=z['values']
                levels=np.stack((v[...,0].mean((1,2))*23.75,(v[...,1]>4).mean((1,2))*1425,(v[...,2]>2).mean((1,2))*1425),axis=1)
                for i in (1,2,3):
                    d=levels[i]-levels[0]
                    pct=100*d[0]/levels[0,0]
                    rows.append([seed,w,period,ARMS[i],pct,*d,*(g@steps[i]),pct<=-1 and max(d[1:])<=1e-8])
    df=pd.DataFrame(rows,columns=['seed','world','period','arm','air_pct','air','nh','do','pred_air','pred_nh','pred_do','pass'])
    df.to_csv(HERE/'review_early.csv',index=False)
    print(df.groupby(['period','world','arm']).agg({'air_pct':'mean','air':'mean','nh':'mean','do':'mean','pass':'sum'}))
    a=df.query("period=='early' and world=='v11' and arm=='air'")
    print('early air step volumes',a.air.round().tolist(),'predictions',a[['pred_air','pred_nh']].mean().values,'correlation',a.air.corr(a.pred_air))
    b=df.query("period=='early' and world=='v11' and arm=='always'")
    print('projected predictions',b[['pred_air','pred_nh']].mean().values)
    p=df.query("period=='late'").pivot(index=['world','seed'],columns='arm',values='nh')
    print('late strictly shorter NH4',sum(p.always<p.air))
    print('individual joint early successes',df.query("period=='early' and arm=='always'").groupby('seed')['pass'].all().sum())
    high=pd.read_csv(HERE/'gates.csv').query('air_cos>0.8').seed
    print('late air decreased in high cosine seeds',df.query("period=='late' and arm=='air' and seed in @high").groupby('world').air.apply(lambda s:(s<0).sum()))


if __name__=='__main__':
    EARLY.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(replay,range(8)))
    report()
