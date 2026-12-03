"""Check fold, intervention-window and decision-time comparisons for the review."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from report import base, targets, interval

HERE = Path(__file__).resolve().parent
panels = []
for fit in base.OLD:
    with (np.load(base.ROOT/f'e1146/fit_{fit}.npz') as a,
          np.load(base.ROOT/f'e1147/fit_{fit}.npz') as b,
          np.load(base.ROOT/f'e1148/fit_{fit}.npz') as c):
        panels.append(np.stack([a['scores'][:,0], a['scores'][:,1], b['scores'],
                                c['scores'][:,0], c['scores'][:,1], a['scores'][:,2]]))
with np.load(base.ROOT/'e1147/predictions.npz') as z:
    level = z['state'][:,:,:,0].mean(1).T
    observed, last = z['observed'], z['last']
    days = z['day']
x = np.mean(panels, axis=0).reshape(6,6,81,4).mean(-1)
pair_rank = rankdata(x[0], axis=-1) + rankdata(x[3], axis=-1)
panel = np.concatenate([x, level[None], pair_rank[None], targets()[None]])
names = ['last','mean','simulated','measured','omit','window','N','rank_sum']
def correlation(indices):
    ranks = rankdata(panel[:,:,indices], axis=-1)
    centered = ranks - ranks.mean(-1, keepdims=True)
    unit = centered / np.linalg.norm(centered, axis=-1, keepdims=True)
    return (unit[:-1] * unit[-1]).sum(-1)
folds = np.array([correlation(ix).mean(-1) for ix in np.array_split(np.arange(81),3)])
pd.DataFrame(folds,columns=names).to_csv(HERE/'review_folds.csv',index=False)
rng = np.random.default_rng(1121)
ix = ((rng.integers(81,size=(399,21,1))+np.arange(4))%81).reshape(399,-1)[:,:81]
scores = np.array([correlation(days_idx) for days_idx in [np.arange(81),*ix]])
rows = []
for a,b in [('last','N'),('mean','N'),('simulated','N'),('omit','N'),('measured','simulated'),('measured','last'),('rank_sum','last')]:
    dif = scores[:,names.index(a)] - scores[:,names.index(b)]
    for j,val in enumerate([dif.mean(-1), *dif.T]):
        rows.append([a,b,j,*interval(val)])
pd.DataFrame(rows,columns=['arm','baseline','window','point','lo','hi']).to_csv(HERE/'review_windows.csv',index=False)
env,_,_ = base.setup()
frac = np.stack([env.day_data[d]['frac'] for d in days])
mean = np.empty_like(observed)
for held in np.array_split(np.arange(81),3):
    train = np.setdiff1d(np.arange(81),held)
    mean[held] = np.stack([frac[train,t:t+12].mean(0) for t in range(12,73,12)])
print('calendar MSE gain',100*(1-np.square(mean-observed).mean()/np.square(last[:,:,None]-observed).mean()))
print('folds',folds.round(3))
print('paired', [r for r in rows if r[2]==0])
