"""Scale policy proposal variation by the logged air on the same 33 days."""
from pathlib import Path
import csv
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=Path('/home/jio/fcsrl_src/results')
with np.load(ROOT/'e1210/v11_0.npz') as z:
    dates=z['days']
    record=z['values'][list(z['arms']).index('record'),:,:,0].reshape(33,5,95)
np.testing.assert_allclose(record, np.broadcast_to(record[:,:1],record.shape))
raw=Path('/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process/train_val_test_online_dataset.csv')
byday={d:[] for d in dates}
with raw.open() as f:
    for row in csv.DictReader(f,delimiter='\t'):
        day=row['DATETIME'][:10]
        if day>dates[-1]:
            break
        if day in byday:
            byday[day].append(sum(float(row[f'Q_air_{k}']) for k in range(1,6)))
logs=np.stack([byday[d][:95] for d in dates])
np.testing.assert_allclose(record[:,0],logs.clip(0,9000),atol=1e-7,rtol=0)
print('raw outside bounds',int(((logs<0)|(logs>9000)).sum()))
rows=[]
for world in ['v11','past148']:
    for seed in range(8):
        with np.load(ROOT/f'e1212/{world}_{seed}.npz') as src:
            q=src['commands'].reshape(3,4,33,5,95)
        for order in [1,2]:
            for period,part in [('early',slice(16)),('late',slice(16,None))]:
                base=abs(np.diff(record[part,0],n=order,axis=-1)).mean()
                for a,arm in enumerate(('full','frozen','prior')):
                    for m,mask in [(0,'sim'),(3,'measured')]:
                        level=abs(np.diff(q[a,m,part],n=order,axis=-1)).mean()
                        rows.append([world,seed,order,period,arm,mask,base,level,level/base])
t=pd.DataFrame(rows,columns='world seed order period arm mask logged proposal ratio'.split())
t.to_csv(HERE/'review_reference.csv',index=False)
print(t.query('order==2').groupby(['world','mask','arm','period']).ratio.mean().unstack().round(3))
print(t.groupby(['order','period']).logged.first())
print(t.query('order==2 and world=="v11" and mask=="measured"').groupby(['arm','period']).proposal.agg(['min','max']))
