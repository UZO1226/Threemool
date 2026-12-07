"""Check training optimality and reconstruct archived outcomes and scores."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.optimize import linprog

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1293_OUT',root/'e1293'))
with np.load(root/'e1287/inputs.npz') as z:
    order = np.argsort(z['days'])
    days,water,air = (z[k][order] for k in ('days','state','zone'))
with np.load(out/'predictions.npz') as z:
    pred,actual,now,arms = z['pred'],z['actual'],z['now'],list(z['arms'])
    weights = {k:z[k] for k in z.files if k.startswith('w_')}
    np.testing.assert_array_equal(z['days'],days[18:])
levels = np.stack([water[...,0],np.max(water[...,2:],axis=-1)],axis=-1)
np.testing.assert_array_equal(actual,levels[18:,5:])
np.testing.assert_array_equal(now,levels[18:,4:-1])
np.testing.assert_array_equal(pred[6],now)
np.testing.assert_allclose(pred[7],now+np.diff(levels[18:,3:95],axis=1))
xs,ds = [],[]
for w,q in zip(water,air):
    total = q.sum(-1)
    frac = q/total[:,None]
    for t in range(4,95):
        xs.append([*np.diff(w[t-4:t+1],axis=0)[::-1].ravel(),np.log1p(total[t-1])-np.log1p(total[t-2])])
        ds.append(frac[t-1]-frac[t-2])
x,d = np.array(xs),np.array(ds)
delta = np.diff(levels[:,4:],axis=1).reshape(-1,2)
worst_gap = 0
for k in range(3):
    a = 18+9*k
    tr,te = slice(91,(a-2)*91),slice(a*91,(a+9)*91)
    normalized = x/np.maximum(np.sqrt(np.mean(x[tr]**2,axis=0)),1e-8)
    pooled = max(np.sqrt(np.mean(d[tr]**2)),1e-8)
    for m,extra in enumerate((None,d,np.sort(d,axis=1))):
        design = normalized if extra is None else np.column_stack((normalized,extra/pooled))
        mat = design[tr]
        left,s,_ = np.linalg.svd(mat,full_matrices=False)
        q = left[:,s>s[0]*1e-10]
        for b in (0,1):
            i = m*2+b
            beta = weights[f'w_{k}_{i}']
            residual = delta[tr]-mat@beta
            np.testing.assert_allclose(pred[i,9*k:9*k+9],now[9*k:9*k+9]+(design[te]@beta).reshape(9,91,2),atol=1e-8)
            if b==0:
                np.testing.assert_allclose(q.T@residual,0.,atol=1e-7)
            else:
                for j in (0,1):
                    dual = linprog(-delta[tr,j],A_eq=q.T,b_eq=np.zeros(q.shape[1]),bounds=(-1,1),method='highs')
                    assert dual.success
                    gap = abs(np.abs(residual[:,j]).sum()+dual.fun)
                    worst_gap = max(worst_gap,gap)
                    assert gap < 1e-5, (k,m,j,gap)
err = pred-actual
daily = pd.read_csv(out/'daily.csv')
alarms = pd.read_csv(out/'alarms.csv')
contrasts = pd.read_csv(out/'contrasts.csv')
assert (len(daily),len(alarms),len(contrasts))==(432,16,7)
metrics = ['nh4','max_do']
for row in daily.itertuples():
    day = list(days[18:]).index(row.day)
    e = err[arms.index(row.arm),day,:,metrics.index(row.target)]
    np.testing.assert_allclose([np.mean(abs(e)),np.sqrt(np.mean(e**2))],[row.mae,row.rmse],atol=1e-12)
    assert row.fold==day//9
for row in alarms.itertuples():
    j = metrics.index(row.target)
    cut = [4,2][j]
    subset = now[...,j]<=cut
    t = actual[...,j]>cut
    p = pred[arms.index(row.arm),...,j]>cut
    assert [subset.sum(),(t&subset).sum(),(p&t&subset).sum(),(p&~t&subset).sum()]==[row.eligible,row.positives,row.tp,row.fp]
rng = np.random.default_rng(0)
indices = np.array([[9*f+(s+j)%9 for f in range(3) for s in rng.integers(9,size=3) for j in range(3)] for _ in range(3000)])
for row in contrasts.itertuples():
    j = metrics.index(row.target)
    change = (np.abs(err[3,...,j])-np.abs(err[arms.index(row.reference),...,j])).mean(1)
    lo,hi = np.percentile(change[indices].mean(1),[2.5,97.5])
    np.testing.assert_allclose([change.mean(),lo,hi],[row.difference,row.lo,row.hi],atol=1e-12)
    assert (hi<0)==row.below_zero
with np.load(root/'e1292/predictions.npz') as old:
    np.testing.assert_array_equal(old['actual'],actual)
    print('unpenalized LS minus e1292 ridge MAE by design/target',
          (np.abs(err[[0,2,4]]).mean((1,2))-np.abs(old['pred'][:3]-actual).mean((1,2))).round(7))
print('Checked LS equations, 18 LAD dual bounds, all predictions, 432 daily scores, seven intervals, 16 alarm rows. Maximum objective gap',worst_gap)
