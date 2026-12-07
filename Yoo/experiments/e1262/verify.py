"""Recount air, thresholds, signed interventions and paired intervals from each path."""
from pathlib import Path
import csv
import os
import numpy as np

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.environ.get('E1262_OUT',root/'e1262'))


def rows(name):
    with (out / name).open() as f:
        return list(csv.DictReader(f))


with np.load(root/'e1260/locked.npz') as z:
    blocks = z['blocks']
    evaluated = z['days'][blocks>0]
groups = [np.flatnonzero(blocks[blocks>0]==j) for j in (1,2,3,4)]
rng = np.random.default_rng(0)
indices = np.column_stack([rng.choice(g,(3000,len(g))) for g in groups])
weights = np.stack([np.bincount(i,minlength=len(evaluated)) for i in indices])/len(evaluated)
ops,effects,day_rows,corr = [rows(x) for x in ('operations.csv','effects.csv','daily.csv','corrections.csv')]
assert [len(t) for t in (ops,effects,day_rows,corr)]==[14,48,720,4]
keys=('air_m3','nh4_minutes','do_minutes')
for w in ('v11','past148'):
    raw = {}
    with np.load(root/'e1258'/f'{w}_A.npz') as z:
        raw['full']=z['trace']
    with np.load(root/'e1261'/f'{w}.npz') as z:
        raw['none']=z['A']
    for m in ('up','down'):
        with np.load(out/f'{w}_{m}.npz') as z:
            raw[m]=z['trace']
        actual,pi,guard=raw[m].transpose(2,0,1)[[0,3,4]]
        np.testing.assert_array_equal(pi[:,24],raw['none'][:,24,0])
        np.testing.assert_array_equal(guard[:,24],raw['full'][:,24,0])
        keep=(guard[:,24:]>pi[:,24:]) if m=='up' else (guard[:,24:]<pi[:,24:])
        np.testing.assert_array_equal(actual[:,24:],np.where(keep,guard[:,24:],pi[:,24:]))
        mask=blocks.repeat(5)>0
        r,=(r for r in corr if r['world']==w and r['mode']==m)
        for what, change in [('recommended',guard-pi),('executed',actual-pi)]:
            v=change[mask,24:]
            assert int(r[what+'_up'])==(v>1).sum() and int(r[what+'_down'])==(v< -1).sum()
    daily={}
    for m, tr in raw.items():
        np.testing.assert_array_equal(tr[:,:24,:3],raw['full'][:,:24])
        obs=tr[blocks.repeat(5)>0].reshape(90,5,95,-1)
        daily[m]=np.column_stack((obs[:,:,:,0].sum((1,2))/20,(obs[:,:,:,1]>4).sum((1,2))*3,
                                  (obs[:,:,:,2]>2).sum((1,2))*3))
        p=[r for r in day_rows if r['world']==w and r['mode']==m]
        np.testing.assert_array_equal([r['day'] for r in p],evaluated)
        np.testing.assert_allclose(daily[m],[[float(r[k]) for k in keys] for r in p])
    for r in [r for r in ops if r['world']==w]:
        cur,ref=(daily[r[x]].mean(0) for x in ('mode','reference'))
        d=cur-ref
        saving=100*(1-cur[0]/ref[0])
        np.testing.assert_allclose([saving,*d],[float(r[k]) for k in ('saving_pct',*keys)],atol=1e-8)
        assert (saving>=1 and (d[1:]<=0).all())==(r['passed']=='True')
    for r in [r for r in effects if r['world']==w]:
        if r['contrast']=='interaction':
            d=(daily['full']-daily['down'])-(daily['up']-daily['none'])
        else:
            a,b=r['contrast'].split('_minus_')
            d=daily[a]-daily[b]
        x=d[:,keys.index(r['metric'])]
        np.testing.assert_allclose([x.mean(),*np.quantile(weights@x,[.025,.975])],
                                   [float(r[k]) for k in ('mean','lower','upper')],atol=1e-8)
print('Verified 14 operational contrasts, 48 interval rows, 720 daily rows and 4 directional counts.')
