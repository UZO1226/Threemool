"""Rebuild saved paths one day at a time and reconstruct daily and interval tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

root = Path('/home/jio/fcsrl_src/results')
parser = argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1359')
out = parser.parse_args().out
z = np.load(root/'e1287/inputs.npz')
order = np.argsort(z['days'])
days,states,flows,exos = [z[k][order] for k in ('days','state','zone','exo')]
table = pd.read_csv(out/'daily.csv').set_index(['fold','date','model','metric'])['mean']
assert len(table)==864 and table.index.is_unique
for f in range(3):
    raw = np.load(out/f'fold{f}.npz')
    saved = raw['paths']
    bank,cap = joblib.load(root/f'e1322/models{f}.joblib')
    fits = joblib.load(root/f'e1358/models{f}.joblib')
    np.testing.assert_equal(raw['models'],list('FABC'))
    np.testing.assert_equal(raw['paths_order'],list('LRX'))
    t = np.arange(8,92)
    np.testing.assert_equal(raw['times'],t)
    for j,day in enumerate(range(18+9*f,27+9*f)):
        assert raw['dates'][j]==days[day]
        for mi,(m,rm) in enumerate(zip('FABC',[[],[14,19],[16,21],[14,16,19,21]])):
            keep = [k for k in range(24) if k not in rm]
            p = saved[j,mi]
            for ai,a in enumerate('LRX'):
                cur = states[day,t].copy()
                for h in range(4):
                    if a=='X' and h:
                        cur = p[0,:,h-1]
                    curr_flow = flows[day,t+h]*(1 if a=='L' else .98)
                    prev_flow = flows[day,t+h-1]*(1 if a=='L' or h==0 else .98)
                    x = np.column_stack((cur,exos[day,t+h],curr_flow/1000,prev_flow/1000))
                    delta = [tree.predict(x) for tree in bank[1]]
                    delta[2] = fits[m].predict(x[:,keep])
                    cur = np.maximum(0,np.minimum(cur+np.column_stack(delta),cap))
                    np.testing.assert_equal(cur,p[ai,:,h])
            l,r,x = p
            keys = ['d15','d60','reset60','state60','do_min','nh_min','mae','persist_mae']
            err = lambda v: np.mean(np.abs(v-states[day,t+4,2]))
            do = (p[:,:,:,2:]>2).any(-1).sum((1,2))
            nh = (p[:,:,:,0]>4).sum((1,2))
            vals = [(r[:,0,2]-l[:,0,2]).mean(),(r[:,3,2]-l[:,3,2]).mean(),
                    (x[:,3,2]-l[:,3,2]).mean(),(r[:,3,2]-x[:,3,2]).mean(),
                    (do[1]-do[0])*15/84,(nh[1]-nh[0])*15/84,err(l[:,3,2]),err(states[day,t,2])]
            for k,v in zip(keys,vals):
                np.testing.assert_allclose(table.loc[f,days[day],m,k],v,atol=1e-12)
intervals = pd.read_csv(out/'intervals.csv')
assert len(intervals)==32 and not intervals.duplicated(['model','metric']).any()
start = np.random.default_rng(0).integers(9,size=(3000,3,3))
for row in intervals.itertuples():
    arr = table.xs((row.model,row.metric),level=('model','metric')).sort_index().values.reshape(3,9)
    draws = sum(arr[k,(start[:,k]+j)%9].sum(1) for j in range(3) for k in range(3))/27
    np.testing.assert_allclose([row.mean,row.lo,row.hi],[arr.mean(),*np.quantile(draws,[.025,.975])],atol=1e-12)
print('Verified all 2268 origins x 4 evaluators x 3 paths x 4 time steps, all 5 states, 864 daily rows and 32 intervals.')
