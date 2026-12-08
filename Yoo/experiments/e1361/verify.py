"""Check archived forecasts and metrics by indexing unique measured transitions."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, default=root/'e1361')
out = parser.parse_args().out
raw = np.load(root/'e1287/inputs.npz')
order = raw['days'].argsort()
daily = pd.read_csv(out/'daily.csv').set_index(['fold','date','mode','minutes','metric']).value
assert len(daily)==1728 and daily.index.is_unique
for f in range(3):
    ref = np.load(root/f'e1360/fold{f}.npz')
    data = np.load(out/f'fold{f}.npz')
    models, caps = joblib.load(root/f'e1322/models{f}.joblib')
    local = joblib.load(root/f'e1326/models{f}.joblib')['local']
    origins = np.arange(8,92)
    np.testing.assert_equal(data['t'], origins)
    np.testing.assert_equal(data['modes'], ['FF','LL'])
    for j, day in enumerate(order[18+f*9:27+f*9]):
        date = raw['days'][day]
        assert data['dates'][j]==date
        s,q,e = [raw[k][day] for k in ('state','zone','exo')]
        for m,(mode,model,columns) in enumerate([('FF',models[1][4],range(24)),('LL',local[2],[*range(14),18,23])]):
            def advance(state, time):
                features = np.column_stack((state,e[time],q[time]/1000,q[time-1]/1000))
                return np.clip(state[:,4]+model.predict(features[:,columns]),0,caps[4])
            unique = np.arange(8,95)
            one_error = advance(s[unique],unique)-s[unique+1,4]
            running = np.zeros(len(origins))
            recursive_state = s[origins]
            for step in range(4):
                time = origins+step
                terminal = s[time+1,4]
                running += one_error[time-8]
                a = data['diagnostic'][j,m,:,step]
                np.testing.assert_allclose(terminal+running,a,atol=1e-12,rtol=0)
                r = advance(recursive_state,time)
                recursive_state = ref['paths'][j,3*m,0,:,step]
                np.testing.assert_equal(recursive_state[:,4],r)
                stay = abs(s[origins,4]-terminal)
                ae,re = abs(running),abs(r-terminal)
                metrics = [stay,ae,re,running,r-terminal-running,(a<0)|(a>caps[4]),ae-stay,re-ae]
                for key,val in zip('mae_P mae_A mae_R observed_residual feedback outside A_minus_P R_minus_A'.split(),metrics):
                    np.testing.assert_allclose(daily.loc[f,date,mode,(step+1)*15,key],val.mean(),atol=1e-12)
starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
rows = pd.read_csv(out/'intervals.csv')
assert len(rows)==64 and not rows.duplicated(['mode','minutes','metric']).any()
for row in rows.itertuples():
    v = daily.xs((row.mode,row.minutes,row.metric),level=('mode','minutes','metric')).sort_index().values.reshape(3,9)
    draws = sum(v[f,(starts[:,f]+h)%9].sum(1) for f in range(3) for h in range(3))/27
    np.testing.assert_allclose([row.mean,row.lo,row.hi,row.fold0,row.fold1,row.fold2],
                               [v.mean(),*np.quantile(draws,[.025,.975]),*v.mean(1)],atol=1e-12)
print('Verified observed residual sums and recursive DO3 at every horizon, 1728 daily rows and 64 intervals.')
