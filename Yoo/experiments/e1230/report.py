"""Calculate the predefined joint gate over paired dates, members and seeds."""
import numpy as np
import pandas as pd
from filtered import ARMS, OUT, TABLES, WORLDS, allowed_days, old

METRICS = ['air','nh4','do','variation']


def metrics(path):
    air,nh,do = path[...,:3].transpose(2,0,1)
    return np.column_stack((air.sum(1)/4,15*(nh>4).sum(1),15*(do>2).sum(1),
                            np.abs(np.diff(air,n=2,axis=1)).mean(1))).mean(0)


def main():
    TABLES.mkdir(exist_ok=True,parents=True)
    rows = []
    for world in WORLDS:
        for seed in range(8):
            key = f'{world}_{seed}.npz'
            with np.load(OUT/key) as result, np.load(old.root/'e1210'/key) as ref:
                for data in (ref,result):
                    np.testing.assert_array_equal(data['days'],allowed_days())
                np.testing.assert_array_equal(result['arms'],ARMS)
                for arm,path in zip(ARMS,result['values']):
                    rows.append([world,seed,arm+'_filtered',*metrics(path)])
                for name in ['full_native','frozen_native','full_zero','record']:
                    rows.append([world,seed,name,*metrics(ref['values'][ref['arms'].tolist().index(name)])])
    levels = pd.DataFrame(rows,columns=['world','seed','method',*METRICS]).set_index(['world','seed','method'])
    levels.to_csv(TABLES/'levels.csv')
    summary = levels.groupby(['world','method']).mean()
    summary.to_csv(TABLES/'summary.csv')
    gates = []
    for arm in ARMS:
        filt = levels.xs(arm+'_filtered',level='method')
        for ref in [arm+'_native','record']:
            baseline = levels.xs(ref,level='method')
            check = pd.DataFrame(dict(air=filt.air<=.99*baseline.air,nh4=filt.nh4<=baseline.nh4,
                                      do=filt['do']<=baseline['do'],smoother=filt.variation<baseline.variation))
            check['joint'] = check[['air','nh4','do']].all(axis=1)
            gates.append(check.assign(arm=arm,reference=ref))
    gates = pd.concat(gates).reset_index()
    gates.to_csv(TABLES/'gates.csv',index=False)
    both = gates.groupby(['arm','reference','seed'])[['air','nh4','do','smoother','joint']].all()
    both.to_csv(TABLES/'paired.csv')
    print(summary.round(2))
    print(both.groupby(['arm','reference']).sum())


if __name__=='__main__':
    main()
