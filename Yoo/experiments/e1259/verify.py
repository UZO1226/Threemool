"""Audit the dates, recorded history, forward folds and selected daily trajectories."""
from pathlib import Path
import csv
from datetime import date,timedelta
import sys
import numpy as np
from sklearn.metrics import roc_auc_score
from lagged import experiment,root,dates,main

out=Path(sys.argv[1])
def read(file):
    with (out/file).open() as f:
        return list(csv.DictReader(f))


train,ev=dates()
allowed=set(train+ev)
prior=lambda d:(date.fromisoformat(str(d))-timedelta(days=1)).isoformat()
_,records=experiment.load_development(None)
with np.load(out/'locked.npz') as z:
    day=z['days']
    n=int(z['train_size'])
    np.testing.assert_array_equal(day,[d for d in train+ev if prior(d) in allowed])
    oldidx=np.array([ev.index(d) for d in day[n:]])
    for d,h in zip(day,z['history']):
        prev=records[prior(d)]
        count_nh=sum(row[0]>4 for row in prev['state'][1:])
        count_do=sum(max(row[2:])>2 for row in prev['state'][1:])
        np.testing.assert_allclose(h,[count_nh*15,count_do*15,sum(prev['air'][:95])*.25],rtol=1e-12)
    forward=read('forward.csv')
    cv=read('cv.csv')
    for name in z['names']:
        rows=[r for r in forward if r['method']==name]
        for k,ix in enumerate(np.array_split(np.arange(n),5)[1:],1):
            subset=[r for r in rows if r['fold']==str(k)]
            np.testing.assert_array_equal([r['day'] for r in subset],day[ix])
            assert all(r['train_end']<prior(day[ix[0]]) for r in subset)
        pooled=next(r for r in cv if r['method']==name and r['fold']=='pooled')
        np.testing.assert_allclose(roc_auc_score([int(r['truth']) for r in rows],[float(r['p']) for r in rows]),float(pooled['auc']))
    scores=read('scores.csv')
    assert len(scores)==48
    for world in ['v11','past148']:
        with np.load(root/'e1252'/f'{world}.npz') as a, np.load(root/'e1256'/f'{world}_M.npz') as m:
            paths=[a['A'].reshape(33,5,95,3)[oldidx],m['trace'][:,:,:3].reshape(33,5,95,3)[oldidx]]
        def trajectory(name):
            if name in ('A','M'):
                return paths[int(name=='M')]
            return np.where((z[name+'_p']>=.5)[:,None,None,None],paths[1],paths[0])
        with np.load(out/f'{world}.npz') as fresh:
            np.testing.assert_array_equal(fresh['days'],day[n:])
            np.testing.assert_allclose(fresh['trace'],trajectory(main).reshape(-1,95,3),rtol=0,atol=1e-6)
        for r in (r for r in scores if r['world']==world):
            select=oldidx<16 if r['period']=='early' else oldidx>=16
            x,b=(trajectory(r[key])[select] for key in ('method','ref'))
            saved=100*(1-x[:,:,:,0].sum()/b[:,:,:,0].sum())
            minutes=[((x[:,:,:,i]>limit).sum()-(b[:,:,:,i]>limit).sum())*3/len(x) for i,limit in [(1,4),(2,2)]]
            np.testing.assert_allclose([saved,*minutes],[float(r[k]) for k in ('saved','nh_delta','do_delta')],atol=1e-8,rtol=0)
            assert (saved>=1 and max(minutes)<=0)==(r['passed']=='True')
print('Verified all matched calendar pairs, lagged features, forward splits, seven pooled AUCs, 48 contrasts and both replay arrays.')

# Independently refit each final classifier from the locked morning inputs and
# verify that evaluation-day labels are unnecessary to reproduce the scores.
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
with np.load(root/'e1258/locked.npz') as old,np.load(out/'locked.npz') as lock:
    idx=lock['source_index']
    n=int(lock['train_size'])
    y=old['y_train'][idx[:n]]
    np.testing.assert_array_equal(y,lock['y_train'])
    for name in lock['names']:
        if name=='history':
            x=lock['history']
        else:
            base=name.split('_')[0]
            x=old[base+'_x'][idx]
            if name.endswith('_history'):
                x=np.column_stack((x,lock['history']))
        model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000))
        model.fit(x[:n],y)
        p=model.predict_proba(x[n:])[:,1]
        np.testing.assert_allclose(p,lock[name+'_p'],atol=1e-7,rtol=0)
print('Independently refitted all seven final classifiers and reproduced the locked probabilities.')
