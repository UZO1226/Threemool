"""Compare within-day changes of the same policy's proposals under four sensor inputs."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.getenv('E1229_OUT',ROOT/'e1229'))
TABLES = Path(os.getenv('E1229_TABLES',HERE))
ARMS = ('full','frozen','prior')
MASKS = ('sim','nh4_measured','other_measured','measured')
WORLDS = ('v11','past148')


def variation(commands,order):
    return np.abs(np.diff(commands,n=order,axis=-1)).mean(axis=-1)


def prepare():
    split = json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']
    excluded = set(split['val']+split['test'])
    for idx in (21,49,77,105,133,161):
        excluded.update(split['train'][idx:idx+7])
    days = [d for d in split['train'][148:188] if d not in excluded]
    assert len(days)==33
    result = np.empty((2,8,3,4,33,5,2))
    for w,world in enumerate(WORLDS):
        for seed in range(8):
            with np.load(ROOT/f'e1212/{world}_{seed}.npz') as src:
                for key,expected in [('days',days),('arms',ARMS),('masks',MASKS)]:
                    np.testing.assert_array_equal(src[key],expected)
                q = src['commands'].reshape(3,4,33,5,95)
            assert np.isfinite(q).all() and q.min()>=0 and q.max()<=9000
            for order in (1,2):
                result[w,seed,...,order-1] = variation(q,order)
    np.savez_compressed(OUT/'variation.npz',values=result,days=days,arms=ARMS,masks=MASKS,worlds=WORLDS)
    return result


def report(result):
    rows = []
    for w,world in enumerate(WORLDS):
        for seed in range(8):
            for a,arm in enumerate(ARMS):
                for period,idx in [('early',slice(16)),('late',slice(16,None))]:
                    sim,nh,other,real = result[w,seed,a,:,idx].mean(axis=(1,2))
                    nh_part = ((nh-sim)+(real-other))/2
                    other_part = ((other-sim)+(real-nh))/2
                    np.testing.assert_allclose(nh_part+other_part,real-sim,atol=1e-8)
                    for k in range(2):
                        rows.append([world,seed,arm,period,k+1,sim[k],real[k],real[k]-sim[k],nh_part[k],other_part[k]])
    byseed = pd.DataFrame(rows,columns='world seed arm period order sim measured gap nh4 other'.split())
    byseed.to_csv(TABLES/'seeds.csv',index=False)
    mean = byseed.drop(columns='seed').groupby(['order','arm','world','period']).mean()
    mean.to_csv(TABLES/'summary.csv')
    q = byseed.loc[byseed.order==2].copy()
    q['positive'] = q.gap>0
    q['nh_larger'] = q.nh4>q.other
    paired = q.groupby(['arm','seed'])[['positive','nh_larger']].all()
    paired['joint'] = paired.all(axis=1)
    paired.to_csv(TABLES/'gate.csv')
    print(mean.loc[(2,'full')].round(3))
    print(paired.groupby('arm').sum())
    print('primary',int(paired.loc['full','joint'].sum()),'/8, gate >= 7')


if __name__=='__main__':
    x = np.array([[1.,2.,3.],[5.,5.,5.],[0.,2.,0.]])
    np.testing.assert_array_equal(variation(x,2),[0,0,4])
    np.testing.assert_array_equal(variation(x,1),[1,0,2])
    OUT.mkdir(exist_ok=True,parents=True)
    TABLES.mkdir(exist_ok=True,parents=True)
    report(prepare())
