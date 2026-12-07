"""Independent reconstruction of quality and flow contrasts from archived paths."""
import numpy as np
import pandas as pd
from replay import out,models,Dynamics

daily=pd.read_csv(out/'daily.csv').set_index(['model','day']).sort_index()
effects=pd.read_csv(out/'effects.csv').set_index('metric')
with np.load(out/'inputs.npz') as z:
    days,blocks,ratio,raw_zone=[z[k] for k in ('days','blocks','ratio','zone')]
legacy,mapped=[Dynamics(models[k]) for k in ('legacy','mapped')]
np.testing.assert_array_equal(legacy.hi,mapped.hi)
for m in range(5):
    for j in (0,1):
        a,b=legacy.models[m][j],mapped.models[m][j]
        np.testing.assert_array_equal(a._baseline_prediction,b._baseline_prediction)
        assert len(a._predictors)==len(b._predictors)
        for old,new in zip(a._predictors,b._predictors):
            np.testing.assert_array_equal(old[0].nodes,new[0].nodes)
for model in models:
    with np.load(out/f'{model}.npz') as z:
        direct,full,obs=[z[k] for k in ('direct','full','observed')]
        np.testing.assert_array_equal(z['days'],days)
        np.testing.assert_array_equal(z['blocks'],blocks)
    assert np.isfinite(full).all() and np.isfinite(direct).all()
    assert full.shape==(45,5,95,5) and direct.shape==(3,45,5,95,5)
    for i,d in enumerate(days):
        do2=[100*np.count_nonzero(path[i,...,3]-obs[i,:,3]>1e-6)/475 for path in direct]
        s=full[i]
        nhlo=100*np.count_nonzero(s[...,0]-obs[i,:,0]<-1e-6)/475
        nhmin=3*((s[...,0]>4).sum()-5*(obs[i,:,0]>4).sum())
        domin=3*((s[...,2:]>2).any(-1).sum()-5*(obs[i,:,2:]>2).any(-1).sum())
        air=raw_zone[i,:95].sum()/4
        cut=(raw_zone[i,None,:95]*ratio[i,:,None,None]).sum()/20
        np.testing.assert_allclose(daily.loc[(model,d)],do2+[nhlo,nhmin,domin,air,cut],atol=1e-9,rtol=0)
groups=[np.flatnonzero(blocks==v) for v in sorted(set(blocks))]
rng=np.random.default_rng(0)
ids=np.column_stack([rng.choice(g,(3000,len(g))) for g in groups])
w=np.stack([np.bincount(ix,minlength=45) for ix in ids])/45
for key, row in effects.iterrows():
    delta=(daily.loc['mapped',key]-daily.loc['legacy',key]).loc[days].to_numpy()
    np.testing.assert_allclose([delta.mean(),*np.quantile(w@delta,[.025,.975])],row[['delta','low','high']],rtol=0,atol=1e-10)
print('All nitrogen tree nodes, baselines, upper bounds, 90 daily summaries, four paired contrasts and intervals verified.')
