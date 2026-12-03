"""Run the fitted and reflected output-layer updates in separate closed loops."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1242'))
from gated import old, allowed_days

OUT=Path(os.getenv('E1245_OUT',old.root/'e1245'))
SOURCE=old.root/'e1242'
PERIODS={'early':SOURCE/'review_early','late':SOURCE}
NAMES=('original','air','projected','reflected')


def reflect(a,p,g):
    if np.array_equal(a,p):
        return p.copy()
    return 2*(a@g@p)/(a@g@a)*a-p


@torch.no_grad()
def run(seed):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    with np.load(SOURCE/f'update_{seed}.npz') as z:
        g=z['gram']
        original,air,p=z['steps'][:3]
        grads=z['half'].mean(0)
    m=reflect(air,p,g)
    steps=np.stack((original,air,p,m))
    np.testing.assert_allclose(m@g@m,p@g@p,rtol=1e-10,atol=1e-14)
    np.testing.assert_allclose(air@g@m,air@g@p,atol=1e-14)
    old.put(OUT/f'update_{seed}.npz',dict(steps=steps,predicted=steps@grads.T,rms=np.sqrt(np.einsum('ij,jk,ik->i',steps,g,steps))))
    agents=[]
    for v in steps:
        a=old.load('full',seed)
        layer=a.pi[-1]
        delta=torch.from_numpy(v).to(layer.weight)
        layer.weight.add_(delta[:-1].reshape_as(layer.weight))
        layer.bias.add_(delta[-1])
        agents.append(a)
    dates=allowed_days()
    _,data=old.load_development(None)
    for w,pth in old.WORLDS.items():
        env=old.HistoryEnv({d:data[d] for d in dates},old.fast.FastDynamics(pth/'surrogate.pkl'))
        for period,folder in PERIODS.items():
            days=dates[:16] if period=='early' else dates[16:]
            vals=[]
            for a in agents:
                raw=old.rollout(env,days,a)
                vals.append(np.stack([raw[k] for k in ('air','nh4','do')],axis=-1))
            with np.load(folder/f'{w}_{seed}.npz') as ref:
                np.testing.assert_equal(ref['values'][:3],vals[:3])
            old.put(OUT/f'{w}_{period}_{seed}.npz',dict(values=vals,day=raw['day'],member=raw['member'],arms=NAMES))
    print('finished',seed,flush=True)


def summarize():
    levels=[]
    scores=[]
    geom=[]
    for s in range(8):
        with np.load(OUT/f'update_{s}.npz') as z:
            for i,arm in enumerate(NAMES):
                geom.append([s,arm,z['rms'][i],*z['predicted'][i]])
        for w in old.WORLDS:
            for period in PERIODS:
                with np.load(OUT/f'{w}_{period}_{s}.npz') as z:
                    v=z['values']
                n=v.shape[1]
                m=np.column_stack((v[...,0].sum((1,2))/(4*n),15*(v[...,1]>4).sum((1,2))/n,15*(v[...,2]>2).sum((1,2))/n))
                for arm,row in zip(NAMES,m):
                    levels.append([s,w,period,arm,*row])
                for i,j in ((2,3),(2,0),(3,0),(2,1)):
                    delta=m[i]-m[j]
                    pct=100*delta[0]/m[j,0]
                    scores.append([s,w,period,NAMES[i],NAMES[j],pct,*delta,delta[1]<0,delta[1]<0 and delta[2]<=0 and delta[0]<=0,pct<=-1 and max(delta[1:])<=0])
    pd.DataFrame(geom,columns=['seed','arm','rms','pred_air','pred_nh','pred_do']).to_csv(OUT/'geometry.csv',index=False)
    pd.DataFrame(levels,columns=['seed','world','period','arm','air','nh','do']).to_csv(OUT/'levels.csv',index=False)
    t=pd.DataFrame(scores,columns=['seed','world','period','arm','ref','air_pct','air_diff','nh_diff','do_diff','nh_shorter','joint','original_target'])
    t.to_csv(OUT/'scores.csv',index=False)
    primary=t.query("arm=='projected' and ref=='reflected'")
    print(primary.groupby(['period','world']).agg({'air_diff':'mean','nh_diff':'mean','do_diff':'mean','nh_shorter':'sum','joint':'sum'}))
    print(primary.groupby(['period','seed'])[['nh_shorter','joint']].all().groupby('period').sum())


if __name__=='__main__':
    np.testing.assert_allclose(reflect(np.array([1.,0]),np.array([1.,2]),np.diag([2.,3.])),[1.,-2])
    OUT.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run,range(8)))
    summarize()
