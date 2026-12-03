"""Compare encoder geometry across seeds on synchronized plant observations."""
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1207'))
from replay import allowed_days, old
sys.path.insert(0,str(HERE.parent/'e1217'))
from fidelity import measurements

OUT=Path(os.getenv('E1225_OUT',old.root/'e1225'))
TABLES=Path(os.getenv('E1225_TABLES',HERE))
ARMS=('full','frozen')
PERIODS={'early':slice(0,16),'late':slice(16,33)}


def cka(x,y):
    x=x.astype(float)-x.mean(0,dtype=float)
    y=y.astype(float)-y.mean(0,dtype=float)
    denom=np.linalg.norm(x.T@x)*np.linalg.norm(y.T@y)
    return np.linalg.norm(x.T@y)**2/denom if denom>0 else np.nan


@torch.no_grad()
def extract():
    days,obs=measurements()
    np.testing.assert_array_equal(days,allowed_days())
    flat=obs.reshape(-1,13)
    normalizer=old.load('frozen',0).obs_normalizer
    common=normalizer(flat)
    for arm in ARMS:
        for seed in range(8):
            agent=old.load(arm,seed)
            fields={}
            for mode,inputs in [('native',agent.obs_normalizer(flat)),('common',common)]:
                tensor=agent._t(inputs)
                latent=agent.fixed_encoder.zs(tensor)
                np.testing.assert_allclose(agent.policy_input(tensor)[:,13:].cpu().numpy(),
                                           latent.cpu().numpy(),atol=1e-7,rtol=0)
                fields[mode]=latent.cpu().numpy().reshape(33,92,-1)
            air=4500*(1+agent.act_det(flat).ravel().astype(float))
            with np.load(old.root/f'e1212/v11_{seed}.npz') as src:
                expected=src['commands'][ARMS.index(arm),3].reshape(33,5,95)[:,0,1:93]
                np.testing.assert_allclose(air.reshape(33,92),expected,atol=.04,rtol=0)
            np.savez_compressed(OUT/f'{arm}_{seed}.npz',days=days,air=air.reshape(33,92),**fields)


def analyze():
    rows=[]
    for arm in ARMS:
        data=[]
        for seed in range(8):
            with np.load(OUT/f'{arm}_{seed}.npz') as z:
                data.append({k:z[k] for k in ('air','native','common')})
        for label,part in PERIODS.items():
            for mode in ('native','common'):
                for a,b in combinations(range(8),2):
                    x,y=[data[s][mode][part] for s in (a,b)]
                    air_gap=abs(data[a]['air'][part]-data[b]['air'][part]).mean()
                    rows.append((arm,label,mode,a,b,cka(x.reshape(-1,x.shape[-1]),y.reshape(-1,y.shape[-1])),air_gap))
    pairs=pd.DataFrame(rows,columns=['arm','period','normalization','a','b','cka','air_gap'])
    pairs.to_csv(TABLES/'pairs.csv',index=False)
    summary=[]
    for (period,mode),part in pairs.groupby(['period','normalization']):
        values=part.pivot(index=['a','b'],columns='arm',values='cka')
        diff=values.full-values.frozen
        summary.append((period,mode,values.full.median(),values.frozen.median(),diff.median(),
                        diff.gt(0).sum(),diff.notna().all() and diff.median()>=.05))
    tab=pd.DataFrame(summary,columns=['period','normalization','full','frozen','median_difference','positive','passes'])
    tab.to_csv(TABLES/'summary.csv',index=False)
    print(tab.to_string(index=False))
    print('primary',tab.passes.sum(),'/ 4')
    corr=pairs.query("normalization=='native'").groupby(['arm','period'])[['cka','air_gap']].corr(method='spearman')
    print(corr.xs('cka',level=2)['air_gap'])


if __name__=='__main__':
    check=np.array([[1.,2.],[4.,3.],[0.,5.]])
    np.testing.assert_allclose(cka(check, 3*check@np.array([[0,-1],[1,0]])+10),1)
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    extract()
    analyze()
