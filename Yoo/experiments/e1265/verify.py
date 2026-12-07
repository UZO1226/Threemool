"""Independently reconstruct the linked diagonal and randomized committee averages."""
import csv
import os
from pathlib import Path
import numpy as np

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1265_OUT',root/'e1265'))

def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))

cs,ops,history=map(read,('contrasts.csv','operations.csv','daily.csv'))
assert (len(cs),len(ops),len(history))==(48,22,1980)
with np.load(root/'e1260/locked.npz') as z:
    use=z['blocks']>0
    days=z['days'][use]
    block=z['blocks'][use]
rng=np.random.default_rng(0)
draws=np.column_stack([rng.choice(np.flatnonzero(block==b),(3000,int(sum(block==b)))) for b in range(1,5)])
weights=np.stack([np.bincount(x,minlength=90) for x in draws])/90

def values(tr):
    x=tr.reshape(90,5,95,-1)
    return np.column_stack((x[:,:,:,0].sum((1,2))/20,3*(x[:,:,:,1]>4).sum((1,2)),
                            3*(x[:,:,:,2]>2).sum((1,2))))

for w in ('v11','past148'):
    with np.load(root/'e1258'/f'{w}_A.npz') as z:
        linked=z['trace'][115:]
    with np.load(root/'e1264'/f'{w}_M.npz') as z:
        stats={'linked':values(linked),'linked_M':values(z['trace'])}
    assembled=np.empty_like(linked)
    for arm in ('none','full5','full5_M',*(f'omit{i}' for i in range(5))):
        with np.load(out/f'{w}_{arm}.npz') as z:
            tr=z['trace']
            np.testing.assert_array_equal(z['plant'],np.tile(np.arange(5),90))
            np.testing.assert_array_equal(z['day'],days)
            assert z['excluded']==(int(arm[-1]) if arm.startswith('omit') else -1)
            if arm.startswith('omit'):
                j=int(arm[-1])
                assembled[j::5]=tr[j::5,:,:3]
            if arm=='none':
                np.testing.assert_allclose(tr[:,:,0],tr[:,:,3],rtol=0,atol=1e-9)
            stats[arm]=values(tr)
    np.testing.assert_array_equal(assembled,linked)
    stats['blind4']=sum(stats[f'omit{i}']/5 for i in range(5))
    for arm,v in stats.items():
        dr=[r for r in history if (r['world'],r['arm'])==(w,arm)]
        np.testing.assert_array_equal([r['day'] for r in dr],days)
        def vector(r):
            return [float(r[key]) for key in ('air_m3','nh4_min','do_min')]
        np.testing.assert_allclose(v,[vector(r) for r in dr])
        row,=[r for r in ops if (r['world'],r['arm'])==(w,arm)]
        np.testing.assert_allclose(v.mean(0),vector(row))
    for row in (r for r in cs if r['world']==w):
        k=('air_pct','nh4_min','do_min').index(row['metric'])
        a,b=stats[row['arm']][:,k],stats[row['ref']][:,k]
        def effect(x,y):
            return 100*(x-y)/y if k==0 else x-y
        observed=effect(a.mean(),b.mean())
        ci=np.quantile(effect(weights@a,weights@b),[.025,.975])
        np.testing.assert_allclose([observed,*ci],[float(row[f]) for f in ('delta','low','high')],atol=1e-9)
print('Verified both exact diagonals, 16 new runs, 22 operating points, 48 paired intervals, 1980 daily rows.')

from members import env_for, experiment, guard_view
experiment.initialize()
env,obs=env_for('v11',days[:2].tolist())
guard=experiment.ctl.brake(experiment.shield_model)
K=len(guard.grid)
state=np.repeat(obs[:,:5].astype(float),K,axis=0)
X=np.column_stack((state,np.repeat(env.x['exo'][:,0],K,axis=0),
                   np.repeat(env.x['frac'][:,0],K,axis=0)*np.tile(guard.grid,len(obs))[:,None]/1000,
                   np.repeat(env.prev_zone,K,axis=0)/1000))
pred=np.stack([np.column_stack([reg.predict(X) for reg in models]) for models in guard.dyn.models])
for omit in range(-1,5):
    include=[i for i in range(5) if i!=omit]
    view=guard_view(env,omit)
    actual=guard._predict(X,np.repeat(view.member,K),5)
    np.testing.assert_allclose(actual,pred[include].mean(0),rtol=0,atol=1e-12)
    nh=np.clip(state[None,:,0]+pred[include,:,0],0,guard.dyn.hi[0])
    margin=np.array([next((m for upper,m in guard.margins if sd<upper),guard.margins[-1][1])
                     for sd in nh.std(0)])
    np.testing.assert_array_equal(guard._adaptive_ok(obs,view).ravel(),nh.mean(0)+margin<=4)
print('Explicit member averaging and adaptive NH4 feasibility agree for six committees on ten states across the candidate grid.')
