"""Verify chronology, regression predictions and date-block estimates from raw rows."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1330_OUT',root/'e1330'))
z = np.load(root/'e1287/inputs.npz')
dates,s,e,q = [z[k] for k in ('days','state','exo','zone')]
days = sorted(dates)
modes = ['base','before','after','both','persistence']
scores = pd.read_csv(out/'daily.csv').set_index(['day','model'])
intervals = pd.read_csv(out/'intervals.csv').set_index(['metric','arm','ref'])
def rows(which,step):
    xx,yy,now = [],[],[]
    for day in which:
        i = np.flatnonzero(dates==day).item()
        for t in range(3,88,step):
            pre = np.array([sum(q[i,t+h]) for h in range(4)])
            post = np.array([sum(q[i,t+h]) for h in range(5,9)])
            x = [*s[i,t],*(s[i,t]-s[i,t-1]),*(s[i,t-1]-s[i,t-2]),*e[i,t],*q[i,t-1],pre.mean()]
            xx.append([*x,*(pre-pre.mean())[:3],*(post-post.mean())[:3]])
            yy.append(s[i,t+4])
            now.append(s[i,t])
    return np.array(xx),np.array(yy),np.array(now)
for f in range(3):
    archive = np.load(out/f'fold{f}.npz')
    train,test = days[1:16+9*f],days[18+9*f:27+9*f]
    np.testing.assert_array_equal(archive['train'],train)
    np.testing.assert_array_equal(archive['days'],np.repeat(test,22))
    np.testing.assert_array_equal(archive['t'],np.tile(list(range(3,88,4)),9))
    x,y,c = rows(train,1)
    xt,yt,ct = rows(test,4)
    np.testing.assert_array_equal(yt,archive['truth'])
    yy = y-c
    for m,extra in enumerate([[],[30,31,32],[33,34,35],list(range(30,36))]):
        cols = list(range(30))+extra
        a = x[:,cols]
        mu,sd = a.mean(0),a.std(0)
        sd[np.ptp(a,axis=0)==0] = 1
        a = (a-mu)/sd
        offset = a.mean(0)
        a -= offset
        beta = np.linalg.solve(a.T@a+np.eye(len(cols)),a.T@(yy-yy.mean(0)))
        p = np.maximum(0, ct+((xt[:,cols]-mu)/sd-offset)@beta+yy.mean(0))
        np.testing.assert_allclose(p,archive['pred'][m],rtol=0,atol=1e-9)
    np.testing.assert_array_equal(ct,archive['pred'][4])
    for m,name in enumerate(modes):
        p = archive['pred'][m]
        for j,day in enumerate(test):
            select = slice(22*j,22*(j+1))
            truth,pred = yt[select],p[select]
            np.testing.assert_allclose(scores.loc[day,name],[f,abs(pred[:,0]-truth[:,0]).mean(),
                                        abs(pred[:,2:].max(1)-truth[:,2:].max(1)).mean()],atol=1e-12)
    print('Verified inputs, targets, ridge predictions and daily scores in fold',f)
starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
blocks = np.concatenate([9*f+(starts[:,f,j,None]+np.arange(3))%9 for f in range(3) for j in range(3)],axis=1)
for key,row in intervals.iterrows():
    metric,a,b = key
    delta = (scores.xs(a,level='model')[metric]-scores.xs(b,level='model')[metric]).sort_index().values
    np.testing.assert_allclose(row,[delta.mean(),*np.percentile(delta[blocks].mean(1),[2.5,97.5])],atol=1e-12)
    print(metric,a,b,'negative days',sum(delta<0),'fold means',delta.reshape(3,9).mean(1))
print('All eight intervals verified')
