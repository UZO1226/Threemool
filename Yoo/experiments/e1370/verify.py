"""Verify cohort identity, one-window rollouts and bootstrap regressions independently."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib

ROOT=Path('/home/jio/fcsrl_src/results')
OUT=ROOT/'e1370'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e1294'))
from recorded import choose
src=np.load(ROOT/'e1287/inputs.npz')
order=src['days'].argsort()
days,s,q,e=(src[k][order] for k in ('days','state','zone','exo'))
cohort=[]
for pair in range(len(days)//2):
    ii=np.array([2*pair,2*pair+1])
    if np.diff(days[ii].astype('datetime64[D]'))[0]>np.timedelta64(7,'D'):
        continue
    w=np.stack([s[ii,:,0],s[ii,:,2:].max(-1)],axis=-1)
    for t,c in choose(q[ii].sum(-1),w)[0]:
        cohort.append((pair,days[ii[c]],days[ii[1-c]],t))
windows=pd.read_csv(ROOT/'e1294/windows.csv')
assert cohort==list(windows[['pair','cut_day','stable_day','slot']].itertuples(index=False,name=None))
bank,cap=joblib.load(OUT/'models.joblib')
deltas={}
for side in ('cut','stable'):
    archive=np.load(OUT/f'{side}.npz')
    np.testing.assert_equal(archive['prior'],np.sort(np.load(ROOT/'e1260/locked.npz')['days'])[:68])
    assert max(archive['prior'])<min(days)
    for i,row in windows.iterrows():
        d=list(days).index(row[f'{side}_day'])
        t=row.slot
        states=[s[d,t+4]]
        np.testing.assert_equal(archive['observed'][i],s[d,t+4])
        np.testing.assert_equal(archive['initial'][i],s[d,t])
        for mode in ('factual','held'):
            v=s[d,t].copy()
            for h in range(4):
                a=t+h if mode=='factual' else t-1
                prev=max(t-1,a-1)
                x=np.r_[v,e[d,t+h],q[d,a]/1000,q[d,prev]/1000][None]
                v=np.minimum(cap,np.maximum(0,v+[tree.predict(x)[0] for tree in bank]))
            np.testing.assert_allclose(v,archive[mode][i],atol=1e-13,rtol=0)
            states.append(v)
        deltas[i,side]=np.asarray(states)-s[d,t]
report=pd.read_csv(OUT/'intervals.csv').set_index(['target','measure'])
saved=pd.read_csv(OUT/'windows.csv').set_index(['target','pair','slot'])
pairs=pd.read_csv(OUT/'pairs.csv').set_index(['target','pair'])
idx=np.random.default_rng(0).integers(15,size=(3000,15))
for name,j in (('NH4',0),('DO3',4)):
    rows=[]
    for i,row in windows.iterrows():
        diff=(deltas[i,'cut']-deltas[i,'stable'])[:,j]
        actual=saved.loc[name,row.pair,row.slot]
        np.testing.assert_allclose(actual[['observed','factual','held']].to_numpy(float),diff,atol=1e-13)
        np.testing.assert_allclose(actual.air_m3,row.air_m3,atol=1e-10)
        rows.append([row.pair,*diff,row.air_m3])
    table=pd.DataFrame(rows,columns=['pair','observed','factual','held','air_m3']).groupby('pair').mean()
    np.testing.assert_allclose(table,pairs.loc[name,table.columns],atol=1e-12)
    vals=table.to_numpy()[:,:3]
    def calc(a):
        y,x,h=a.T
        beta,offset=np.linalg.lstsq(np.c_[x,np.ones(len(x))],y,rcond=None)[0]
        mae=abs(y-x).mean()
        return [beta,offset,mae,mae-abs(h-y).mean(),mae-abs(y).mean()]
    boot=np.array([calc(vals[draw]) for draw in idx])
    loo=np.array([calc(np.delete(vals,i,axis=0)) for i in range(15)])
    expected=np.c_[calc(vals),np.quantile(boot,[.025,.975],axis=0).T,np.full(5,3000),loo.min(0),loo.max(0)]
    np.testing.assert_allclose(report.loc[name].values,expected,atol=1e-11)
print('Verified selection, 40 matched starting states and outcomes, 80 four-step five-state rollouts, 15 pair means per target, all interval and leave-one-pair-out results.')
