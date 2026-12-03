"""Reconstruct period levels and replay the peer's fixed bias comparison."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transfer import HERE,OUT,PERIODS,allowed_days,old

BIAS=Path(os.getenv('E1243_BIAS',old.root/'e1243/review_bias'))


@torch.no_grad()
def run(s):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    a=old.load('full',s)
    a.pi[-1].bias.add_(-.011)
    dates=allowed_days()
    _,data=old.load_development(None)
    rows=[]
    for w,p in old.WORLDS.items():
        env=old.HistoryEnv({d:data[d] for d in dates},old.fast.FastDynamics(p/'surrogate.pkl'))
        for period,folder in PERIODS.items():
            days=dates[:16] if period=='early' else dates[16:]
            ep=[(d,m) for d in days for m in range(5)]
            with np.load(folder/f'{w}_{s}.npz') as z:
                assert list(zip(z['day'],z['member']))==ep
                base=z['values'][0]
            raw=old.rollout(env,days,a)
            bias=np.stack([raw[k] for k in ('air','nh4','do')],axis=-1)
            obs=env.reset(ep)
            direct=np.empty_like(base[...,0])
            for t in range(env.T):
                direct[:,t]=(a.act_det(obs)[:,0].astype(float)+1)*4500-base[:,t,0]
                obs,_,_,done,_=env.step(base[:,t,0]/4500-1)
                np.testing.assert_allclose(env.state[:,0],base[:,t,1],atol=1e-8,rtol=0)
            old.put(BIAS/f'{w}_{period}_{s}.npz',dict(values=bias,direct=direct,day=raw['day'],member=raw['member']))
            with np.load(OUT/f'{w}_{period}_{s}.npz') as z:
                c=z['commands'][1]
            policy=((c[1,0]-c[0,0])+(c[1,1]-c[0,1]))/2
            path=((c[0,1]-c[0,0])+(c[1,1]-c[1,0]))/2
            native=base[...,0].mean()*23.75
            total=(bias[...,0]-base[...,0]).mean()*23.75
            dirmean=direct.mean()*23.75
            rows.append([s,w,period,policy.mean()*23.75,path.mean()*23.75,
                    (c[0,1]-c[0,0]).mean()*23.75,(c[1,1]-c[1,0]).mean()*23.75,
                    total,dirmean,total-dirmean,100*total/native])
    return rows


if __name__=='__main__':
    BIAS.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(2) as pool:
        rows=[r for group in pool.map(run,range(8)) for r in group]
    tab=pd.DataFrame(rows,columns=['seed','world','period','policy','path','order0','order1','bias_total','bias_direct','bias_path','bias_pct'])
    tab.to_csv(HERE/'review_bias.csv',index=False)
    print(tab.groupby(['world','period']).mean().round(3).to_string())
    pivot=tab.set_index(['seed','world','period'])
    gap=pivot.xs('late',level='period')-pivot.xs('early',level='period')
    print('maximum order spread',abs(gap.order0-gap.order1).groupby('world').max().to_dict())
    print('negative path terms',tab.groupby(['world','period']).path.apply(lambda x:(x<0).sum()).to_dict())
    print('seeds meeting joint criterion',gap.assign(p=(gap.policy+gap.path>0)&(gap.path>gap.policy)).groupby('seed').p.all().to_dict())
