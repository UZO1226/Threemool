"""Reconstruct every forecast from raw arrays and verify each count and interval."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
parser = argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1360')
out = parser.parse_args().out
raw = np.load(root/'e1287/inputs.npz')
order = np.argsort(raw['days'])
dates,s,e,q = [raw[k][order] for k in ('days','state','exo','zone')]
table = pd.read_csv(out/'daily.csv').set_index(['fold','date','model','metric']).value
assert len(table)==864 and table.index.is_unique
for f in range(3):
    z = np.load(out/f'fold{f}.npz')
    p = z['paths']
    bank,cap = joblib.load(root/f'e1322/models{f}.joblib')
    local = joblib.load(root/f'e1326/models{f}.joblib')['local']
    np.testing.assert_equal(z['models'],['FF','LF','FL','LL'])
    np.testing.assert_equal(z['arms'],['logged','reduced'])
    t = np.arange(8,92)
    np.testing.assert_equal(z['t'],t)
    for j,day in enumerate(range(18+9*f,27+9*f)):
        date = dates[day]
        assert z['dates'][j]==date
        truth = (s[day,t[:,None]+np.arange(1,5),2:]>2).any(-1)
        for m,mode in enumerate(z['models']):
            for ai,scale in enumerate([1.,.98]):
                state = s[day,t]
                for h in range(4):
                    prev = q[day,t+h-1]*(scale if h else 1.)
                    flow = q[day,t+h]*scale
                    x = np.column_stack((state,e[day,t+h],flow/1000,prev/1000))
                    dx = [tree.predict(x) for tree in bank[1]]
                    for pos,(col,reg) in enumerate(zip((3,4),local[1:])):
                        if mode[pos]=='L':
                            inp=np.column_stack((state,e[day,t+h],flow[:,col]/1000,prev[:,col]/1000))
                            dx[col] = reg.predict(inp)
                    state = np.clip(state+np.stack(dx,axis=-1),0,cap)
                    np.testing.assert_equal(state,p[j,m,ai,:,h])
            flags = (p[j,m,:,:,:,2:]>2).any(-1).astype(int)
            nh = (p[j,m,:,:,:,0]>4).astype(int)
            a = flags[1]-flags[0]
            b = nh[1]-nh[0]
            if m==0:
                ref = a.copy()
            want = [a.mean()*60,b.mean()*60,(flags[0]!=truth).mean(),(a==1).sum(),
                    (a==-1).sum(),(b==1).sum(),(b==-1).sum(),((ref*a)==1).sum()]
            keys='do_min nh_min factual_do_error do_cut_only do_log_only nh_cut_only nh_log_only same_flip'.split()
            for key,value in zip(keys,want):
                np.testing.assert_allclose(table.loc[f,date,mode,key],value,atol=1e-12)
tab = pd.read_csv(out/'intervals.csv')
assert len(tab)==14 and not tab.duplicated(['model','metric']).any()
start = np.random.default_rng(0).integers(9,size=(3000,3,3))
for row in tab.itertuples():
    w = table.xs(row.metric,level='metric').unstack()
    v = (w.LL+w.FF-w.FL-w.LF if row.model=='interaction' else w[row.model]).values.reshape(3,9)
    draws = sum(v[k,(start[:,k]+h)%9].sum(1) for h in range(3) for k in range(3))/27
    np.testing.assert_allclose([row.mean,row.lo,row.hi],[v.mean(),*np.quantile(draws,[.025,.975])],atol=1e-12)
print('Verified 2268 origins, four evaluator combinations, two airflow paths, four transitions, five states, 864 daily rows and 14 intervals.')
