"""Recompute the review contrasts with measured future levels and date resampling."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
with np.load(root/'e1287/inputs.npz') as raw:
    state = raw['state'][np.argsort(raw['days'])[18:]]
series = np.stack((state[...,0],state[...,2:].max(-1)),axis=-1)
with np.load(root/'e1293/predictions.npz') as z:
    y,now = series[:,5:],series[:,4:95]
    np.testing.assert_array_equal(z['actual'],y)
    np.testing.assert_array_equal(z['now'],now)
    p,arms = z['pred'],list(z['arms'])
rng = np.random.default_rng(0)
sample = ((rng.integers(0,9,(3000,3,3))[...,None]+np.arange(3))%9+9*np.arange(3)[None,:,None,None]).reshape(3000,27)
err = p-y
rows = []
for target,j in [('nh4',0),('max_do',1)]:
    a = arms.index('lad_named')
    for metric,score in [('mae',abs(err[...,j]).mean(2)),('rmse',np.sqrt((err[...,j]**2).mean(2)))]:
        for ref in ('lad_base','lad_sorted','persistence'):
            diff = score[a]-score[arms.index(ref)]
            rows.append((target,metric,ref,diff.mean(),*np.percentile(diff[sample].mean(1),[2.5,97.5]),sum(diff<0)))
extra=pd.DataFrame(rows,columns='target metric reference mean lo hi days_lower'.split())
extra.to_csv(Path(__file__).with_name('review_contrasts.csv'),index=False)
print(extra.to_string(index=False))
change = abs(y[...,1]-now[...,1]).ravel()
for arm in ('ls_named','lad_named','persistence'):
    i = arms.index(arm)
    dp = abs(p[i,...,1]-now[...,1]).ravel()
    e = abs(err[i,...,1]).ravel()
    high = change>np.percentile(change,90)
    print(arm,'predicted |change| median, fraction <.01, MAE quiet/large',np.median(dp),(dp<.01).mean(),e[~high].mean(),e[high].mean())
rows=[]
for arm,forecast in zip(arms,p):
    for j,limit in enumerate((4,2)):
        t=y[...,j]>limit
        alarm=forecast[...,j]>limit
        rows.append((arm,j,t.sum(),(alarm&t).sum(),(alarm&~t).sum()))
pd.DataFrame(rows,columns='arm target_index positives tp fp'.split()).to_csv(Path(__file__).with_name('review_alarms.csv'),index=False)
