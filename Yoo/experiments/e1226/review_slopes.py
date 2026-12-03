"""Audit signed responses to an observed NH4 update from the four saved commands."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
HERE = Path(__file__).resolve().parent


def main():
    with np.load(ROOT/'e1212/v11_observations.npz') as source:
        obs = source['real'].reshape(33,5,95,13)[:,0]
        days = source['days']
    times = np.arange(4,93)
    update = obs[:,times,0].astype(float)-obs[:,times-1,0].astype(float)
    print('absolute update, fraction below 0.05',abs(update).mean(),(abs(update)<.05).mean())
    rows = []
    for arm in ('full','frozen'):
        for seed in range(8):
            with np.load(ROOT/f'e1226/{arm}_{seed}.npz') as source:
                np.testing.assert_array_equal(source['times'],times)
                np.testing.assert_array_equal(source['days'],days)
                q = source['commands']
            encoded = ((q[1,1]-q[1,0])+(q[0,1]-q[0,0]))/2
            total = q[1,1]-q[0,0]
            for period,part in [('early',slice(16)),('late',slice(16,None)),('pooled',slice(None))]:
                x = update[part].ravel()
                for name,y in [('total',total),('encoded',encoded),('direct',total-encoded)]:
                    response = y[part].ravel()
                    design = np.column_stack([np.ones_like(x),x])
                    slope = np.linalg.lstsq(design,response,rcond=None)[0][1]
                    origin = np.dot(x,response)/np.dot(x,x)
                    rows.append((period,arm,seed,name,slope,origin,abs(response).mean()))
    table = pd.DataFrame(rows,columns='period arm seed path slope origin absolute'.split())
    table.to_csv(HERE/'review_slopes.csv',index=False)
    print(table.groupby(['period','arm','path'])[['slope','origin','absolute']].mean().round(3))
    t = table.query("path=='total'")
    print(t.groupby(['period','arm']).slope.agg(['min','max']).round(1))
    a = t.pivot(index=['period','seed'],columns='arm',values='absolute')
    print('total absolute full larger', (a.full>a.frozen).groupby('period').sum())


if __name__ == '__main__':
    main()
