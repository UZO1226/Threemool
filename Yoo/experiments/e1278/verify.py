"""Independently enumerate both leaves and audit the saved choices against raw windows."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1278_OUT',root/'e1278'))
rules=pd.read_csv(out/'rules.csv',float_precision='round_trip')
choices=pd.read_csv(out/'choices.csv')
effects=pd.read_csv(out/'effects.csv')
daily=pd.read_csv(out/'daily.csv')
for w in ('v11','past148'):
    with np.load(root/'e1277'/f'{w}.npz') as z:
        keys=z['keys']
        tr=z['paths']
        dates=z['days']
    with np.load(root/'e1276'/f'{w}.npz') as z:
        sc=z['scores'][z['keys'][:,1]<=83]
    with np.load(root/'e1275'/f'{w}_reachable.npz') as z:
        hist=z['trace']
    i,t=keys.T
    da=i//5
    a,b=hist[i,t-1],hist[i,t-2]
    x=np.column_stack((a[:,1],a[:,2],a[:,0],a[:,1]-b[:,1],a[:,0]-b[:,0],sc))
    totals=np.stack([tr[:,:,:,0].sum(-1)*.25,15*np.sum(tr[:,:,:,1]>4,axis=-1),
                     15*np.sum(tr[:,:,:,2]>2,axis=-1)],axis=-1)
    train=da<45
    test=~train
    v=totals[:,train]
    for rec in rules[rules.source==w].itertuples():
        width={'constant':0,'sensors':5,'combined':10}[rec.policy]
        ref=v[0].sum(0)
        best=min(z[0] for z in v.sum(1) if (z[1:]<=ref[1:]).all())
        for col in range(width):
            for cut in np.percentile(x[train,col],[25,50,75]):
                left=x[train,col]<=cut
                if left.all() or not left.any():
                    continue
                con=v[:,left].sum(1)[:,None]+v[:,~left].sum(1)[None,:]
                valid=con[(con[:,:,1:]<=ref[1:]).all(2)]
                best=min(best,valid[:,0].min())
        chosen=np.where(x[train,rec.j]<=rec.threshold,rec.left,rec.right)
        realized=v[chosen,np.arange(len(chosen))].sum(0)
        assert (realized[1:]<=ref[1:]).all()
        np.testing.assert_allclose(realized[0],best,rtol=1e-12)
    for (src,p),tab in choices[choices.target==w].groupby(['source','policy']):
        np.testing.assert_array_equal(tab[['path','t']],keys[test])
        np.testing.assert_array_equal(tab.date,dates[da[test]])
        arm=tab.arm.to_numpy()
        obs=totals[:,test]
        if src in ('v11','past148'):
            rec=rules[(rules.source==src)&(rules.policy==p)].iloc[0]
            np.testing.assert_array_equal(arm,np.where(x[test,rec.j]<=rec.threshold,rec.left,rec.right))
        elif src=='future':
            for j,k in enumerate(arm):
                feasible=[h for h in range(3) if p=='min_air' or (obs[h,j,1:]<=obs[0,j,1:]).all()]
                assert k==min(feasible,key=lambda h:obs[h,j,0])
        else:
            assert (arm=='PSR'.index(p)).all()
        delta=obs[arm,np.arange(len(arm))]-obs[0]
        target=daily[(daily.target==w)&(daily.source==src)&(daily.policy==p)]
        for line in target.itertuples():
            mask=tab.date==line.date
            np.testing.assert_allclose(delta[mask].sum(0),[line.air_diff,line.nh_diff,line.do_diff],atol=1e-7)
            assert sum(mask)==line.n
        rec=effects[(effects.target==w)&(effects.source==src)&(effects.policy==p)].iloc[0]
        np.testing.assert_allclose(delta.mean(0)*[100/obs[0,:,0].mean(),1,1],
                                   [rec.air_pct,rec.nh_minutes,rec.do_minutes],atol=1e-9)
    print(w,'train/test windows',sum(train),sum(test),'active dates',len(set(da[train])),len(set(da[test])),
          'calendar',dates[[0,44,45,-1]],'rules, keys, oracle and daily differences checked')
