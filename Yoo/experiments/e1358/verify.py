"""Reconstruct all four fits and verify predictions and reported statistics."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

root = Path('/home/jio/fcsrl_src/results')
parser = argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1358')
out = parser.parse_args().out
raw = np.load(root/'e1287/inputs.npz')
order = np.argsort(raw['days'])
dates,state,exo,flow = [raw[k][order] for k in ('days','state','exo','zone')]
daily = pd.read_csv(out/'daily.csv').set_index(['fold','date','arm'])
assert len(daily)==135 and daily.index.is_unique
for f in range(3):
    file = np.load(out/f'fold{f}.npz')
    start = 18+9*f
    np.testing.assert_equal(file['train'],dates[1:start-2])
    np.testing.assert_equal(file['dates'],dates[start:start+9])
    np.testing.assert_equal(file['times'],np.arange(8,92))
    packed = joblib.load(out/f'models{f}.joblib')
    assert set(packed)==set('FABC')
    train_day,train_t = np.indices((15+9*f,95)).reshape(2,-1)
    eval_day,eval_t = np.indices((9,84)).reshape(2,-1)
    train_day += 1
    eval_day += start
    eval_t += 8
    def matrix(d,t):
        return np.column_stack((state[d,t],exo[d,t],flow[d,t]/1000,
                                flow[d,np.maximum(0,t-1)]/1000))
    xx = matrix(train_day,train_t)
    yy = state[train_day,train_t+1,2]-state[train_day,train_t,2]
    vx = matrix(eval_day,eval_t)
    old = state[eval_day,eval_t,2]
    truth = state[eval_day,eval_t+1,2].reshape(9,84)
    cap = max(1.,1.2*state[1:start-2,:,2].max())
    np.testing.assert_equal(file['target'],truth)
    for name,removed in [('F',[]),('A',[14,19]),('B',[16,21]),('C',[14,16,19,21]),('P',[])]:
        if name=='P':
            pred = old.reshape(9,84)
        else:
            keep = [c for c in range(24) if c not in removed]
            constraint = [int(c in [16,21]) for c in keep]
            model = HistGradientBoostingRegressor(max_iter=100,learning_rate=.08,
                    max_leaf_nodes=15,min_samples_leaf=20,random_state=0,
                    early_stopping=False,monotonic_cst=constraint)
            model.fit(xx[:,keep],yy)
            delta = model.predict(vx[:,keep])
            np.testing.assert_equal(delta,packed[name].predict(vx[:,keep]))
            pred = np.clip(old+delta,0,cap).reshape(9,84)
        np.testing.assert_equal(file[name],pred)
        for j,date in enumerate(file['dates']):
            a,y = pred[j],truth[j]
            expected = [abs(a-y).mean(),((a>2)&(y>2)).sum(),((a>2)&(y<=2)).sum(),
                        ((a<=2)&(y>2)).sum()]
            np.testing.assert_allclose(daily.loc[f,date,name],expected,atol=1e-12)
tab = pd.read_csv(out/'intervals.csv').set_index('contrast')
assert set(tab.index)=={'A-F','A-B','B-F','C-B','C-A','F-P'} and tab.index.is_unique
start = np.random.default_rng(0).integers(9,size=(3000,3,3))
w = daily.mae.unstack()
for contrast,row in tab.iterrows():
    a,b = contrast.split('-')
    v = (w[a]-w[b]).values.reshape(3,9)
    draws = sum(v[k,(start[:,k]+h)%9].sum(1) for k in range(3) for h in range(3))/27
    np.testing.assert_allclose(row,[v.mean(),*np.quantile(draws,[.025,.975])],atol=1e-12)
print('Verified 12 fits, all 2268 target observations and five predictions per origin, 135 daily rows, six intervals.')
