"""Post-review within-world support diagnostics on the original air curves."""
from pathlib import Path
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results/e169/main')
curves=pd.read_csv(root/'curves.csv')
rows=[]
for (seed,world),group in curves.groupby(['seed','world']):
    methods={name:g.sort_values('scale') for name,g in group.groupby('method')}
    lo=max(g.air.min() for g in methods.values())
    hi=min(g.air.max() for g in methods.values())
    assert lo<hi
    grid=np.linspace(lo,hi,21)
    mean={}
    for name,g in methods.items():
        c=g.groupby('air').cost.mean().sort_index()
        mean[name]=np.interp(grid,c.index,c).mean()
    rows.append(dict(seed=seed,world=world,low_air=lo,high_air=hi,
                     difference=mean['fcsrl']-mean['ppo'],
                     decreasing_curves=sum((g.air.diff()<0).any() for g in methods.values())))
out=pd.DataFrame(rows)
out.to_csv(root/'within_world.csv',index=False)
print(out.pivot(index='seed',columns='world',values='difference'))
print('Nonmonotone:',out.decreasing_curves.sum())
