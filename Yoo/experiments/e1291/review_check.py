"""Check signs, alarms and simple comparisons directly against measured targets."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
with np.load(root/'e1287/inputs.npz') as raw:
    order = np.argsort(raw['days'])
    s = raw['state'][order]
    dates = raw['days'][order]
with np.load(root/'e1291/predictions.npz') as z:
    pred, arms = z['pred'], z['arms']
    np.testing.assert_array_equal(z['days'],dates[18:])
    series = np.stack((s[...,0],s[...,2:].max(-1)),axis=-1)
    actual = series[18:,3:96]
    np.testing.assert_array_equal(z['actual'],actual)
now = series[18:,2:95]
error = pred-actual
flags = pred > [4,2]
true = actual > [4,2]
print('max DO means by period', [series[a:b,:,1].mean() for a,b in [(0,18),(18,27),(27,36),(36,45)]])
rows = []
for a,name in enumerate(arms):
    print(name,'signed DO errors',error[a,...,1].mean(),error[a,...,1].reshape(3,9,93).mean((1,2)))
    for j,target in enumerate(('NH4','DO')):
        p,y = flags[a,...,j],true[...,j]
        rows.append((name,target,y.sum(),(p&y).sum(),(p&~y).sum(),(p!=flags[0,...,j]).sum()))
table = pd.DataFrame(rows,columns='arm target positive tp fp changed_from_base'.split())
table.to_csv(Path(__file__).with_name('review_alarms.csv'),index=False)
print(table.to_string(index=False))
mae = np.abs(error).mean(2)
rng = np.random.default_rng(0)
index = ((rng.integers(0,9,(3000,3,3))[...,None]+np.arange(3))%9+9*np.arange(3)[None,:,None,None]).reshape(3000,27)
for i,j in [(4,0),(3,1),(0,0)]:
    d = mae[1,:,j]-mae[i,:,j]
    print('zone minus',arms[i],j,d.mean(),np.quantile(d[index].mean(1),[.025,.975]),'folds',d.reshape(3,9).mean(1),'top3 share',np.sort(abs(d))[-3:].sum()/abs(d).sum())
print('NH4 new entries',np.sum(true[...,0] & (now[...,0]<=4)))
