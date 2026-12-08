"""Independent day-by-day reconstruction from the fit splits and recorded sensors."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

base = Path('/home/jio/fcsrl_src/results')
out = base / 'e1365'
raw = np.load(base / 'e1287/inputs.npz')
order = raw['days'].argsort()
dates, s, e, q = (raw[k][order] for k in ('days', 'state', 'exo', 'zone'))
days = pd.read_csv(out / 'daily.csv').set_index(['fold','mode','date'])
intervals = pd.read_csv(out / 'intervals.csv').set_index(['mode','measure'])
assert len(days) == 54 and len(intervals) == 14
totals = {k: [] for k in ('FF', 'LL')}
for f in range(3):
    result = np.load(out / f'fold{f}.npz')
    train = q[1:16+9*f, :95].reshape(-1, 5)
    lo, hi = train.min(0), train.max(0)
    np.testing.assert_equal(result['lower'], lo)
    np.testing.assert_equal(result['upper'], hi)
    np.testing.assert_equal(result['train'], dates[1:16+9*f])
    bank, cap = joblib.load(base / f'e1322/models{f}.joblib')
    local = joblib.load(base / f'e1326/models{f}.joblib')['local'][2]
    for j in range(9):
        d = 18+9*f+j
        assert result['dates'][j] == dates[d]
        t = np.arange(8, 92)
        actual, held = q[d,t], q[d,t-1]
        mirrored = 2*held-actual
        inputs = [actual, held, mirrored]
        keep = np.ones(len(t), dtype=bool)
        for cmd in inputs:
            for z in range(5):
                keep &= np.isfinite(cmd[:,z]) & (cmd[:,z] >= max(0,lo[z])) & (cmd[:,z] <= hi[z])
        np.testing.assert_equal(result['mask'][j], keep)
        np.testing.assert_allclose(result['commands'][:,j], inputs, atol=1e-10)
        truth = s[d,t+1,4]
        np.testing.assert_equal(result['truth'][j], truth)
        for m, (mode, tree) in enumerate(zip(('FF','LL'), (bank[1][4], local))):
            def predict(times, command):
                prev = q[d,np.maximum(times-1,0)]
                if m:
                    command, prev = command[:,4:5], prev[:,4:5]
                return tree.predict(np.c_[s[d,times], e[d,times], command/1000, prev/1000])
            history = np.arange(4,91)
            errors = s[d,history+1,4] - np.clip(s[d,history,4]+predict(history,q[d,history]),0,cap[4])
            bias = np.lib.stride_tricks.sliding_window_view(errors,4).mean(1)
            preds = [np.clip(s[d,t,4]+predict(t,cmd)+bias,0,cap[4]) for cmd in inputs]
            preds.append(s[d,t,4])
            stored = result['pred'][m,:,j]
            assert np.isnan(stored[:,~keep]).all()
            np.testing.assert_allclose(stored[:,keep], np.asarray(preds)[:,keep], rtol=0, atol=1e-12)
            err = np.abs(np.asarray(preds)[:,keep]-truth[keep])
            row = days.loc[f,mode,dates[d]]
            assert row.n == keep.sum()
            for a, name in enumerate('AHMP'):
                np.testing.assert_allclose(row[name], err[a].sum(), atol=1e-12)
                if a:
                    diff = err[0]-err[a]
                    assert (row[name+'_win'],row[name+'_tie'],row[name+'_loss']) == ((diff<0).sum(),(diff==0).sum(),(diff>0).sum())
            totals[mode].append([keep.sum(), *err.sum(1)])
seeds = np.random.default_rng(0).integers(0,9,(3000,3,3))
samples = np.array([[f*9+(v+offset)%9 for f,blocks in enumerate(draw) for v in blocks for offset in range(3)] for draw in seeds])
for mode, rows in totals.items():
    n, *arms = np.array(rows).T
    estimates = dict(zip('AHMP',arms))
    for other in 'MHP':
        estimates['A-'+other] = arms[0]-estimates[other]
    for name, values in estimates.items():
        row = intervals.loc[mode,name]
        den = n[samples].sum(1)
        valid = den > 0
        assert row.undefined == (~valid).sum()
        if n.sum():
            np.testing.assert_allclose([row.estimate,row.lo,row.hi],
                [sum(values)/sum(n), *np.percentile(values[samples][valid].sum(1)/den[valid],[2.5,97.5])], atol=1e-12)
print('Verified raw masks, historical residuals, 15-minute predictions, daily errors and bootstrap intervals.')
