"""Reconstruct the masked fit, predictions, daily metrics and paired intervals."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

root = Path('/home/jio/fcsrl_src/results')
parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, default=root/'e1352')
out = parser.parse_args().out
z = np.load(root/'e1287/inputs.npz')
sort = np.argsort(z['days'])
days, s, e, q = [z[k][sort] for k in ('days','state','exo','zone')]
daily = pd.read_csv(out/'daily.csv').set_index(['fold','date','arm'])
assert daily.index.is_unique and len(daily) == 189
for f in range(3):
    old = np.load(root/f'e1347/fold{f}.npz')
    res = np.load(out/f'fold{f}.npz')
    bank, cap = joblib.load(root/f'e1322/models{f}.joblib')
    bank = bank[1]
    first = 18 + 9*f
    train = np.arange(1, first-2)
    np.testing.assert_equal(res['train'], days[train])
    xx, yy = [], []
    for d in train:
        for t in range(95):
            xx.append(np.r_[s[d,t,:4], 0., e[d,t], q[d,t]/1000, q[d,max(0,t-1)]/1000])
            yy.append(s[d,t+1,4]-s[d,t,4])
    model = clone(bank[4]).fit(xx, yy)
    saved = joblib.load(out/f'model{f}.joblib')
    u = np.tile(np.arange(7,84,4), 9)
    d = np.arange(first, first+9).repeat(20)
    dates = days[d]
    np.testing.assert_equal(res['u'], u)
    np.testing.assert_equal(res['dates'], dates)
    obs = np.stack([s[d,u+2+h] for h in range(8)], axis=1)
    actual = obs[...,2:].max(-1)
    truth = actual > 2
    for a, idx in enumerate([4,0]):
        air = old['air'][idx]
        for m, name in enumerate(('N','M','H','K')):
            if name == 'K' and a == 1:
                continue
            current = s[d,u+1]
            seq = []
            for h in range(8):
                prev = air[:,h-1] if h else q[d,u]
                x = np.column_stack((current,e[d,u+1+h],air[:,h]/1000,prev/1000))
                if name != 'K':
                    inc = np.stack([b.predict(x) for b in bank], axis=1)
                    if name == 'H':
                        inc[:,4] = 0.
                    if name == 'M':
                        x[:,4] = 0.
                        inc[:,4] = model.predict(x)
                        np.testing.assert_equal(saved.predict(x), inc[:,4])
                    raw = current + inc
                    np.testing.assert_equal(res['clipped'][a,m,:,h], (raw[:,4]<0)|(raw[:,4]>cap[4]))
                    current = np.clip(raw,0,cap)
                    np.testing.assert_equal(current,res['paths'][a,m,:,h])
                seq.append(current)
            p = np.stack(seq, axis=1)
            if name == 'N':
                np.testing.assert_equal(p,old['paths'][idx])
            mx, nh = p[...,2:].max(-1), p[...,0]
            for day in np.unique(dates):
                b = dates == day
                pred, event = mx[b]>2, truth[b]
                errors = [abs(mx[b]-actual[b]).mean(),abs(p[b,:,4]-obs[b,:,4]).mean(),
                          abs(nh[b]-obs[b,:,0]).mean()]
                outcomes = [air[b].sum()/80, nh[b,-1].mean(), (nh[b]>4).sum()*.75, pred.sum()*.75]
                alerts = [(pred & event).sum(), (pred & ~event).sum(), (~pred & event).sum()]
                if a:
                    errors, alerts = [np.nan]*3, [np.nan]*3
                if name == 'K':
                    outcomes = [np.nan]*4
                key = name if name == 'K' else 'LF'[a]+name
                np.testing.assert_allclose(daily.loc[f,day,key], errors+outcomes+alerts, atol=1e-9)
starts = np.random.default_rng(0).integers(9, size=(3000,3,3))
tab = pd.read_csv(out/'intervals.csv')
assert len(tab)==21 and not tab.duplicated(['metric','left','right']).any()
for r in tab.itertuples():
    v = daily[r.metric].unstack('arm')
    arr = (v[r.left]-v[r.right]).values.reshape(3,9)
    boot = sum(arr[i,(starts[:,i]+j)%9].sum(1) for i in range(3) for j in range(3))/27
    np.testing.assert_allclose([r.mean,r.lo,r.hi], [arr.mean(),*np.quantile(boot,[.025,.975])], atol=1e-9)
print('Verified 3 independent DO3 refits, 540 windows, six paths per window, clipping, 189 daily rows and 21 intervals.')
