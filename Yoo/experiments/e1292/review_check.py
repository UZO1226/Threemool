"""Verify retrospective reviewer contrasts and the scale of the observed DO changes."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
with np.load(root/'e1287/inputs.npz') as raw:
    states = raw['state'][np.argsort(raw['days'])[18:]]
both = np.stack([states[...,0],states[...,2:].max(-1)],axis=-1)
with np.load(root/'e1292/predictions.npz') as z:
    np.testing.assert_array_equal(z['actual'],both[:,5:])
    np.testing.assert_array_equal(z['now'],both[:,4:-1])
    pred,actual,now = z['pred'],z['actual'],z['now']
    assert list(z['arms']) == ['base','named','sorted','persistence','slope']
rng = np.random.default_rng(0)
idx = ((rng.integers(0,9,(3000,3,3))[...,None]+np.arange(3))%9+9*np.arange(3)[None,:,None,None]).reshape(3000,27)
err = pred-actual
rows = []
for name,j,i,ref,rmse in [('sorted_base_nh',0,2,0,False),('sorted_base_do',1,2,0,False),
                         ('base_slope_nh',0,0,4,False),('named_persist_do_rmse',1,1,3,True)]:
    errors = err[...,j]
    scores = np.sqrt((errors**2).mean(-1)) if rmse else abs(errors).mean(-1)
    delta = scores[i]-scores[ref]
    lo,hi = np.percentile(delta[idx].mean(1),[2.5,97.5])
    rows.append((name,delta.mean(),lo,hi))
table = pd.DataFrame(rows,columns=['comparison','mean','lo','hi'])
table.to_csv(Path(__file__).with_name('review_contrasts.csv'),index=False)
print(table.to_string(index=False))
change = abs(actual[...,1]-now[...,1])
print('DO delta median, p99, max, fraction below .01',np.median(change),np.quantile(change,.99),change.max(),(change<.01).mean())
top = np.sort(change.ravel())[-int(np.ceil(.01*change.size)):]
print('largest 1% by count:',len(top),'sum squared share',np.sum(top**2)/np.sum(change**2))
print('pooled DO RMSE (named,persist)',np.sqrt((err[[1,3],...,1]**2).mean(axis=(1,2))))
for high in (False,True):
    mask = (change>np.quantile(change,.9))==high
    print('above p90',high,'count',mask.sum(),'DO MAE named,persist',np.abs(err[[1,3],...,1][:,mask]).mean(1))
print('different named/sorted alarm decisions (NH4,DO)',np.sum((pred[1]>[4,2])!=(pred[2]>[4,2]),axis=(0,1)))
