"""Rebuild inputs per day and solve each calibration over its breakpoints."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, default=root/'e1366')
dest = parser.parse_args().out
raw = np.load(root/'e1287/inputs.npz')
order = raw['days'].argsort()
dates, water, inflow, air = (raw[k][order] for k in ('days','state','exo','zone'))
daily = pd.read_csv(dest/'daily.csv').set_index(['fold','mode','date','group'])
intervals = pd.read_csv(dest/'intervals.csv').set_index(['mode','group','measure'])
assert len(daily)==162 and len(intervals)==54
for f in range(3):
    result = np.load(dest/f'fold{f}.npz')
    indices = np.arange(16+9*f,27+9*f)
    np.testing.assert_equal(dates[indices],result['dates'])
    banks, cap = joblib.load(root/f'e1322/models{f}.joblib')
    trees = (banks[1][4],joblib.load(root/f'e1326/models{f}.joblib')['local'][2])
    train = air[1:16+9*f,:95].reshape(-1,5)
    lo, hi = train.min(0), train.max(0)
    for m, (mode, tree) in enumerate(zip(('FF','LL'),trees)):
        signals, responses = [], []
        for j,d in enumerate(indices):
            def raw_estimate(t, q):
                prev = air[d,t-1]
                if m:
                    q, prev = q[:,4:5], prev[:,4:5]
                return water[d,t,4]+tree.predict(np.c_[water[d,t],inflow[d,t],q/1000,prev/1000])
            t = np.arange(8,92)
            h = np.arange(4,91)
            residual = water[d,h+1,4]-np.clip(raw_estimate(h,air[d,h]),0,cap[4])
            bias = np.array([sum(residual[k:k+4])/4 for k in range(84)])
            a,b = (np.clip(raw_estimate(t,q)+bias,0,cap[4]) for q in (air[d,t],air[d,t-1]))
            p,y = water[d,t,4],water[d,t+1,4]
            np.testing.assert_allclose(result['pair'][m,:,j], [a,b], atol=1e-12,rtol=0)
            np.testing.assert_equal(result['truth'][j],y)
            np.testing.assert_equal(result['current'][j],p)
            signals.append([a-b,b-p,a-p])
            responses.append(y-p)
            if j==1:
                gains=[]
                for x in np.array(signals).transpose(1,0,2):
                    x,ycal=x.ravel(),np.ravel(responses)
                    nz=x!=0
                    candidates=np.unique(np.clip(np.r_[0.,1.,ycal[nz]/x[nz]],0,1))
                    loss=np.abs(ycal[None,:]-candidates[:,None]*x).sum(1)
                    g=result['weights'][m,len(gains)]
                    assert np.isclose(g, candidates[loss.argmin()], atol=1e-10,rtol=0) or (loss.min()==loss[0] and g==0)
                    gains.append(g)
            if j<2:
                continue
            q,past=air[d,t],air[d,t-1]
            keep=np.ones(84,bool)
            for cmd in (q,past,2*past-q):
                keep &= ((cmd>=lo)&(cmd<=hi)&(cmd>=0)&np.isfinite(cmd)).all(1)
            np.testing.assert_equal(result['mask'][j-2],keep)
            pred=[p+g*x for g,x in zip(gains,signals[-1])]+[p,p+(a-b)]
            np.testing.assert_allclose(result['pred'][m,:,j-2], pred,rtol=0,atol=1e-12)
            for group,ok in [('all', np.ones(84,bool)),('in',keep),('out',~keep)]:
                row=daily.loc[f,mode,dates[d],group]
                assert row.n==sum(ok)
                np.testing.assert_allclose(row[['I','B','T','P','I1']],np.abs(np.asarray(pred)[:,ok]-y[ok]).sum(1),atol=1e-12)
starts=np.random.default_rng(0).integers(0,9,(3000,3,3))
ix=np.array([[f*9+(start+offset)%9 for f,blocks in enumerate(draw) for start in blocks for offset in (0,1,2)] for draw in starts])
for (mode,group,measure),row in intervals.iterrows():
    table=daily.xs((mode,group),level=('mode','group')).sort_index()
    values=(table[measure] if '-' not in measure else table.I-table[measure.split('-')[1]]).to_numpy()
    n=table.n.to_numpy()
    assert n.sum()==row.n
    denom=n[ix].sum(1)
    good=denom>0
    np.testing.assert_allclose([row.estimate,row.lo,row.hi],[sum(values)/sum(n),*np.percentile(values[ix][good].sum(1)/denom[good],[2.5,97.5])],atol=1e-12)
print('Verified all fold forecasts, 18 fitted weights, support masks, 162 daily rows and 54 intervals.')
