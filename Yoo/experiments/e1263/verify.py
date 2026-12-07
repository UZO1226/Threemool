"""Recompute fixed-budget and closed-loop metrics from action, call and outcome logs."""
import csv
import os
from pathlib import Path
import pickle
import numpy as np

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.getenv('E1263_OUT',root/'e1263'))
def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))

rank,op,day=(read(n) for n in ('fixed_budget.csv','operations.csv','daily.csv'))
assert (len(rank),len(op),len(day))==(8,12,1080)
with (out/'locked.pkl').open('rb') as f:
    models=pickle.load(f)
for w in ('v11','past148'):
    with np.load(out/f'{w}_teacher.npz') as z:
        days=z['day'][23:]
        change=((z['teacher'][115:,24:]+1)*4500-(z['proposal'][115:,24:]+1)*4500).ravel()
    with np.load(out/f'{w}_audit.npz') as z:
        y=np.select([change>1,change< -1],[1,-1],default=0)
        np.testing.assert_array_equal(y,z['truth'])
        np.testing.assert_array_equal(days,z['day'])
        for r in (r for r in rank if r['world']==w):
            p=z[r['method']]
            n=len(p)//10
            top=np.lexsort((np.arange(len(p)),-p))[:n]
            assert int(r['budget'])==n and int(r['steps'])==len(y)
            recall=[]
            for label,num in [('up',1),('down',-1)]:
                good=(y[top]==num).sum()
                total=(y==num).sum()
                assert (good,total)==(int(r[label+'_hit']),int(r[label+'_n']))
                recall.append(good/total if total else np.nan)
            np.testing.assert_allclose(float(r['macro_recall']),np.mean(recall))
    with np.load(root/'e1258'/f'{w}_A.npz') as z:
        ref=z['trace'][115:]
    for r in (r for r in op if r['world']==w):
        m=r['method']
        if m=='full':
            tr=ref; calls=31950
        elif m=='none':
            with np.load(root/'e1261'/f'{w}.npz') as z:
                tr=z['A'][115:]
            calls=0
        else:
            with np.load(out/f'{w}_{m}.npz') as z:
                tr=z['trace']
                np.testing.assert_array_equal(z['day'],days)
                np.testing.assert_array_equal(z['called'],z['score']>=models[m][1])
                calls=z['called'].sum()
        np.testing.assert_array_equal(tr[:,:24],ref[:,:24])
        assert int(r['post_queries'])==calls
        def levels(x):
            x=x.reshape(90,5,95,3)
            return np.column_stack((x[:,:,:,0].sum((1,2))/20,(x[:,:,:,1]>4).sum((1,2))*3,
                                    (x[:,:,:,2]>2).sum((1,2))*3))
        a,b=levels(tr),levels(ref)
        dr=[x for x in day if x['world']==w and x['method']==m]
        np.testing.assert_array_equal([x['day'] for x in dr],days)
        np.testing.assert_allclose(a,[[float(x[k]) for k in ('air_m3','nh4_min','do_min')] for x in dr])
        d=(a-b).sum(0)/len(days)
        saved=100*(1-a[:,0].sum()/b[:,0].sum())
        np.testing.assert_allclose([saved,d[1],d[2],100*calls/31950],
                                   [float(r[k]) for k in ('saved_pct','delta_nh4','delta_do','query_pct')],atol=1e-8)
        assert (calls/31950<=.15 and max(d[1:])<=0)==(r['query_quality_pass']=='True')
        assert (saved>=1 and max(d[1:])<=0)==(r['air_quality_pass']=='True')
print('Verified 8 fixed-budget rows, 12 policies by world, 1080 daily rows, locked thresholds and 24-step prefixes.')
