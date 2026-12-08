"""Rebuild each schedule from dated measurements and replay every saved outcome."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, default=root/'e1356')
out = parser.parse_args().out
raw = np.load(root/'e1287/inputs.npz')
order = np.argsort(raw['days'])
dates,state,flow,exo = [raw[k][order] for k in ('days','state','zone','exo')]
index = ['fold','date','model','metric','arm']
table = pd.read_csv(out/'daily.csv').set_index(index).value
assert len(table)==27*2*4*7 and table.index.is_unique
arms = ['L','D','H','L2','D2','H2']
times = np.arange(8,92)
for f in range(3):
    trees, cap = joblib.load(root/f'e1322/models{f}.joblib')
    mask = joblib.load(root/f'e1352/model{f}.joblib')
    file = np.load(out/f'fold{f}.npz')
    commands, paths = file['air'],file['paths']
    np.testing.assert_equal(file['arms'],arms)
    np.testing.assert_equal(file['models'],['N','M'])
    np.testing.assert_equal(file['t'],times)
    for j,date in enumerate(file['dates']):
        day = 18+9*f+j
        assert dates[day]==date
        values = {}
        for a,arm in enumerate(arms):
            cur = np.repeat(state[day,times][None],2,axis=0)
            prev = flow[day,times-1]
            volume = np.zeros(len(times))
            for h in range(4):
                offsets = {'L':h,'D':h-1,'H':-1}
                command = flow[day,times+offsets[arm[0]]].copy()
                if arm.endswith('2'):
                    command *= .98
                np.testing.assert_equal(command,commands[j,a,:,h])
                volume += command.sum(1)/4
                for m in range(2):
                    x = np.column_stack((cur[m],exo[day,times+h],command/1000,prev/1000))
                    inc = [reg.predict(x) for reg in trees[1]]
                    if m:
                        x[:,4] = 0
                        inc[4] = mask.predict(x)
                    cur[m] = np.clip(cur[m]+np.column_stack(inc),0,cap)
                    np.testing.assert_equal(cur[m],paths[j,m,a,:,h])
                prev = command
            for m,model in enumerate(('N','M')):
                p = paths[j,m,a]
                measures = {'volume':volume,'nh_minutes':15*np.sum(p[:,:,0]>4,axis=1),
                            'do_minutes':15*np.sum(np.any(p[:,:,2:]>2,axis=2),axis=1),
                            'terminal_nh':p[:,-1,0]}
                for key,v in measures.items():
                    values[model,key,arm] = v
                    np.testing.assert_allclose(table.loc[f,date,model,key,arm],np.mean(v),atol=1e-10)
        for model in ('N','M'):
            for key in measures:
                l,d,h = (values[model,key,arm] for arm in 'LDH')
                np.testing.assert_allclose(table.loc[f,date,model,key,'distance'],
                                           (abs(d-l)-abs(h-l)).mean(),atol=1e-10)
intervals = pd.read_csv(out/'intervals.csv')
assert len(intervals)==74 and not intervals.duplicated(['model','metric','contrast']).any()
starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
for row in intervals.itertuples():
    w = table.xs((row.model,row.metric),level=('model','metric')).unstack()
    if row.contrast=='distance':
        v = w.distance
    else:
        a,b = row.contrast.split('-')
        v = w[a] - (.99*w.L if b=='0.99L' else w[b])
    arr = v.values.reshape(3,9)
    draws = sum(arr[k,(starts[:,k]+h)%9].sum(1) for k in range(3) for h in range(3))/27
    np.testing.assert_allclose([row.mean,row.lo,row.hi],
                               [v.mean(),*np.quantile(draws,[.025,.975])],atol=1e-9)
print('Verified 2268 origins, six command schedules, twelve water paths per origin, 1512 daily entries and 74 intervals.')
