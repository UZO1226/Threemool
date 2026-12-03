"""Audit pair construction, sensor outcomes, air schedules and crossed tree rollouts."""
from itertools import groupby
import json

import numpy as np
import pandas as pd
from contrast import HERE, OUT, TABLES, old


def main():
    splits=json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']
    allowed=splits['train'][148:161]+splits['train'][168:188]
    days=[]
    for _,items in groupby(enumerate(allowed),key=lambda item:np.datetime64(item[1]).astype(int)-item[0]):
        seq=[day for _,day in items]
        days.extend(seq[:len(seq)//2*2])
    assert len(set(days))==len(days)
    _,records=old.load_development(None)
    table=pd.read_csv(TABLES/'pairs.csv').set_index(['world','metric','first'])
    scores=pd.read_csv(TABLES/'scores.csv').set_index(['world','metric','reference'])
    assert len(table)==2*len(days) and len(scores)==8 and table.index.is_unique
    for name,folder in old.WORLDS.items():
        with np.load(OUT/f'{name}.npz') as new, np.load(old.root/f'e1210/{name}_0.npz') as baseline:
            np.testing.assert_array_equal(new['days'],days)
            paths=new['paths']
            real=baseline['values'][list(baseline['arms']).index('record')].reshape(33,5,95,5)
            np.testing.assert_allclose(paths[0],real[[allowed.index(d) for d in days],:,:,:3],atol=1e-8,rtol=0)
            for i,d in enumerate(days):
                for mode in range(2):
                    air=records[days[i^mode]]['air'][:-1].clip(0,9000)
                    np.testing.assert_allclose(paths[mode,i,:,:,0],np.tile(air,(5,1)),atol=1e-8,rtol=0)
            sample=[0,1,len(days)-2,len(days)-1]
            slow=old.fast.Dynamics(folder/'surrogate.pkl')
            member=np.array([0,1,3,4])
            states=np.stack([records[days[i]]['state'][0] for i in sample])
            prev=np.stack([records[days[i]]['zone'][0] for i in sample])
            for t in range(95):
                zone=np.stack([records[days[i]]['frac'][t]*paths[1,i,m,t,0] for i,m in zip(sample,member)])
                exo=np.stack([records[days[i]]['exo'][t] for i in sample])
                states=slow.step(states,exo,zone,prev,member)
                prev=zone
                np.testing.assert_allclose(paths[1,sample,member,t,1:],np.column_stack([states[:,0],states[:,2:].max(1)]),atol=1e-9,rtol=0)
            for metric,idx,cut in [('nh4',1,4),('do',2,2)]:
                model=(paths[...,idx]>cut).sum(axis=-1).sum(axis=-1)*3
                truth=[]
                for day in days:
                    obs=records[day]['state'][1:]
                    flag=(obs[:,0]>cut) if metric=='nh4' else (obs[:,2:]>cut).any(1)
                    truth.append(15*sum(flag))
                tab=table.xs((name,metric),level=('world','metric')).loc[days[::2]]
                np.testing.assert_array_equal(tab.second,days[1::2])
                diffs=np.diff(np.stack([truth,*model]).reshape(3,-1,2),axis=2)[:,:,0]
                np.testing.assert_allclose(tab[['observed','own','swapped']],diffs.T)
                for ref,pred in [('swapped',diffs[2]),('zero',0)]:
                    a=abs(diffs[1]-diffs[0])
                    b=abs(pred-diffs[0])
                    row=scores.loc[name,metric,ref]
                    np.testing.assert_allclose([a.mean(),b.mean(),(a-b).mean()],[row.own_mae,row.reference_mae,row.difference])
                    assert (sum(a<b),sum(a==b),sum(a>b),a.mean()<b.mean())==(row.wins,row.ties,row.losses,row.passes)
            print(name,len(days)//2,'disjoint adjacent pairs verified, two crossed pairs checked with original trees')
    print('Verified eight comparisons and both archived factual paths')


if __name__=='__main__':
    main()
