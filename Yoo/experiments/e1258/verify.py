"""Recompute branch decisions and water-quality outcomes from individual trajectory columns."""
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit

out=Path(sys.argv[1])
root=Path('/home/jio/fcsrl_src/results')


def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))


def daily(t):
    t=t.reshape(-1,5,95,t.shape[-1])
    return np.stack([t[:,:,:,0].sum((1,2))*.25/5,(t[:,:,:,1]>4).sum((1,2))*3,
                     (t[:,:,:,2]>2).sum((1,2))*3],axis=1)


def true_labels(delta):
    return ((delta[:,:,0]<0) & (delta[:,:,1]<=0) & (delta[:,:,2]<=0)).all(0)


with np.load(out/'locked.npz') as lock:
    n=len(lock['train_days'])
    days=lock['eval_days']
    assert n==113 and len(days)==33 and max(lock['train_days'])<min(days)
    pred=read('predictions.csv')
    assert [r['day'] for r in pred]==list(days)
    for name in lock['names']:
        features=lock[name+'_x']
        train=features[:n].astype(float)
        np.testing.assert_allclose(lock[name+'_mean'],train.mean(0),atol=1e-6)
        p=lock[name+'_p']
        if name+'_coef' in lock:
            z=(features[n:].astype(float)-lock[name+'_mean'])/lock[name+'_scale']
            expected=expit((z@lock[name+'_coef'].T).ravel()+lock[name+'_intercept'])
            np.testing.assert_allclose(expected,p,atol=1e-6,rtol=0)
        else:
            np.testing.assert_array_equal(p,np.full(len(days),lock['y_train'][0]))
        np.testing.assert_array_equal(lock[name+'_use_m'],p>=.5)
        np.testing.assert_allclose(p,[float(r[name]) for r in pred])
    train_delta=[]
    eval_delta=[]
    rows=read('scores.csv')
    assert len(rows)==28
    for world in ('v11','past148'):
        pair=[]
        for arm in 'AM':
            with np.load(out/f'{world}_{arm}.npz') as z:
                np.testing.assert_array_equal(z['day'],lock['train_days'])
                pair.append(daily(z['trace']))
        train_delta.append(pair[1]-pair[0])
        with np.load(root/'e1252'/f'{world}.npz') as z:
            np.testing.assert_array_equal(z['day'],days)
            a=daily(z['A'])
        with np.load(root/'e1256'/f'{world}_M.npz') as z:
            np.testing.assert_array_equal(z['day'],days)
            m=daily(z['trace'])
        eval_delta.append(m-a)
        for r in rows:
            if r['world']!=world:
                continue
            sl=slice(16) if r['period']=='early' else slice(16,None)
            def level(name):
                use=np.array([float(row[name])>=.5 for row in pred])
                return np.where(use[:,None],m,a)[sl].mean(0)
            x,b=level(r['method']),level(r['ref'])
            values=[100*(1-x[0]/b[0]),x[1]-b[1],x[2]-b[2]]
            np.testing.assert_allclose(values,[float(r[k]) for k in ('saved_pct','delta_nh4','delta_do')],atol=1e-9,rtol=0)
            assert (values[0]>=1 and max(values[1:])<=0)==(r['passed']=='True')
    np.testing.assert_array_equal(true_labels(np.array(train_delta)),lock['y_train'])
    np.testing.assert_array_equal(true_labels(np.array(eval_delta)),[int(r['y']) for r in pred])
print('Reproduced training and evaluation labels, probe scores, date assignments and 28 control comparisons.')
