"""Evaluate the incremental effect of each fixed update on the four-policy ensemble."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1218'))
from ensemble import old, allowed_days, GROUPS
OUT=Path(os.getenv('E1250_OUT',old.root/'e1250'))
SOURCE=old.root/'e1242'
ARMS=('original','air','projected')


@torch.no_grad()
def run(world):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    dates=allowed_days()
    _,records=old.load_development(None)
    ep=list(product(dates,range(5)))
    env=old.HistoryEnv({d:records[d] for d in dates},old.fast.FastDynamics(old.WORLDS[world]/'surrogate.pkl'))
    for group,seeds in GROUPS.items():
        for idx,arm in enumerate(ARMS):
            agents=[]
            for seed in seeds:
                agent=old.load('full',seed)
                if idx:
                    layer=agent.pi[-1]
                    with np.load(SOURCE/f'update_{seed}.npz') as z:
                        v=torch.from_numpy(z['steps'][idx]).to(layer.weight)
                    layer.weight.add_(v[:-1].reshape_as(layer.weight))
                    layer.bias.add_(v[-1])
                agents.append(agent)
            obs=env.reset(ep)
            paths=np.empty((len(ep),env.T,3))
            proposals=np.empty((len(agents),len(ep),env.T))
            for t in range(env.T):
                actions=np.stack([agent.act_det(obs)[:,0] for agent in agents]).astype(float)
                proposals[:,:,t]=4500*(1+actions)
                obs,_,_,done,info=env.step(actions.mean(0))
                paths[:,t]=np.column_stack((info['air'],env.state[:,0],env.state[:,2:].max(1)))
            assert done and np.isfinite(paths).all()
            np.testing.assert_allclose(paths[...,0],proposals.mean(0),atol=1e-8,rtol=0)
            if not idx:
                with np.load(old.root/f'e1218/{world}_{group}_full.npz') as ref:
                    np.testing.assert_array_equal(paths,ref['values'])
                    np.testing.assert_array_equal(proposals,ref['proposals'])
            old.put(OUT/f'{world}_{group}_{arm}.npz',dict(values=paths,proposals=proposals,seeds=seeds,
                    day=[d for d,_ in ep],member=[m for _,m in ep]))
        print('completed',world,group,flush=True)


def levels(v):
    return np.stack([v[...,0].sum(-1).mean(-1)*.25,(v[...,1]>4).sum(-1).mean(-1)*15,
                     (v[...,2]>2).sum(-1).mean(-1)*15],axis=-1)


def contrast(a,b):
    return np.array([100*(1-a[0]/b[0]),a[1]-b[1],a[2]-b[2]])


def summarize():
    points,rows=[],[]
    for w,group in product(old.WORLDS,GROUPS):
        paths=[]
        for arm in ARMS:
            with np.load(OUT/f'{w}_{group}_{arm}.npz') as z:
                paths.append(z['values'])
        for period,part,folder in [('early',slice(0,80),SOURCE/'review_early'),('late',slice(80,None),SOURCE)]:
            ensemble=levels(np.stack(paths)[:,part])
            individual=[]
            for seed in GROUPS[group]:
                with np.load(folder/f'{w}_{seed}.npz') as z:
                    individual.append(levels(z['values'][:3]))
            solo=np.mean(individual,axis=0)
            for kind,m in [('ensemble',ensemble),('solo',solo)]:
                for arm,v in zip(ARMS,m):
                    points.append([w,group,period,kind,arm,*v])
            for i,j in ((1,0),(2,0),(2,1)):
                e=contrast(ensemble[i],ensemble[j])
                s=contrast(solo[i],solo[j])
                rows.append([w,group,period,ARMS[i],ARMS[j],*e,*s,*(e-s),
                             e[0]>=1-1e-8 and max(e[1:])<=1e-8])
    pd.DataFrame(points,columns='world group period kind arm air nh do'.split()).to_csv(OUT/'levels.csv',index=False)
    pd.DataFrame(rows,columns='world group period arm ref saving nh_diff do_diff solo_saving solo_nh solo_do interaction_saving interaction_nh interaction_do passed'.split()).to_csv(OUT/'scores.csv',index=False)


if __name__=='__main__':
    np.testing.assert_allclose(contrast([99.,5.,3.],[100.,5.,4.]),[1.,0.,-1.])
    OUT.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run,old.WORLDS))
    summarize()
