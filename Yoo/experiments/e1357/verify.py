"""Check paths from raw flows and allocations by averaging all 120 zone orders."""
import argparse
from itertools import permutations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
parser = argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1357')
out = parser.parse_args().out
raw = np.load(root/'e1287/inputs.npz')
order = np.argsort(raw['days'])
dates,s,e,q = [raw[k][order] for k in ('days','state','exo','zone')]
daily = pd.read_csv(out/'daily.csv').set_index(['fold','date','model','sensor','minute'])
assert daily.index.is_unique and len(daily)==324
for f in range(3):
    file = np.load(out/f'fold{f}.npz')
    outcomes,phi = file['paths'],file['phi']
    banks,cap = joblib.load(root/f'e1322/models{f}.joblib')
    masked = joblib.load(root/f'e1352/model{f}.joblib')
    day,t = np.indices((9,84)).reshape(2,-1)
    day += 18+9*f
    t += 8
    np.testing.assert_equal(file['dates'],dates[day.reshape(9,84)[:,0]])
    np.testing.assert_equal(file['masks'],np.arange(32))
    np.testing.assert_equal(file['t'],np.arange(8,92))
    ref = np.load(root/f'e1356/fold{f}.npz')['paths']
    for old,new in [(0,0),(3,31)]:
        np.testing.assert_equal(outcomes[:,:,new],ref[:,:,old])
    for mask in range(32):
        cur = np.stack([s[day,t],s[day,t]])
        prev = q[day,t-1]
        for h in range(4):
            flow = q[day,t+h].copy()
            for k in range(5):
                if mask & (1<<k):
                    flow[:,k] *= .98
            for m in range(2):
                x = np.column_stack((cur[m],e[day,t+h],flow/1000,prev/1000))
                inc = [tree.predict(x) for tree in banks[1]]
                if m:
                    x[:,4] = 0
                    inc[4] = masked.predict(x)
                cur[m] = np.clip(cur[m]+np.column_stack(inc),0,cap)
                np.testing.assert_equal(cur[m].reshape(9,84,5),outcomes[:,m,mask,:,h])
            prev = flow
    attribution = np.zeros_like(phi)
    for seq in permutations(range(5)):
        mask = 0
        for k in seq:
            nxt = mask | (1<<k)
            attribution[:,:,k] += outcomes[:,:,nxt]-outcomes[:,:,mask]
            mask = nxt
    attribution /= 120
    np.testing.assert_allclose(attribution,phi,atol=1e-12,rtol=0)
    for j,date in enumerate(file['dates']):
        for m,model in enumerate(('N','M')):
            for k in (2,3,4):
                for h in (0,3):
                    parts = attribution[j,m,:,:,h,k]
                    a = parts[k]
                    b = sum(v for i,v in enumerate(parts) if i!=k)
                    alone = outcomes[j,m,1<<k,:,h,k]-outcomes[j,m,0,:,h,k]>1e-12
                    up = outcomes[j,m,31,:,h,k]-outcomes[j,m,0,:,h,k]>1e-12
                    pos = a>1e-12
                    expected = [(abs(b)-abs(a)).mean(),abs(a).mean(),abs(b).mean(),
                                up.sum(),(pos & up).sum(),(alone & up).sum(),pos.sum(),alone.sum()]
                    np.testing.assert_allclose(daily.loc[f,date,model,f'DO{k-1}',(h+1)*15],expected,atol=1e-12)
intervals = pd.read_csv(out/'intervals.csv')
assert len(intervals)==12 and not intervals.duplicated(['model','sensor','minute']).any()
starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
for r in intervals.itertuples():
    values = daily.xs((r.model,r.sensor,r.minute),level=('model','sensor','minute')).gap
    arr = values.sort_index().values.reshape(3,9)
    draws = sum(arr[k,(starts[:,k]+h)%9].sum(1) for k in range(3) for h in range(3))/27
    np.testing.assert_allclose([r.mean,r.lo,r.hi],[arr.mean(),*np.quantile(draws,[.025,.975])],atol=1e-12)
print('Verified 2268 origins x 32 subsets x 2 models x 4 steps, all five states, 120-order attributions, 324 daily entries and 12 intervals.')
