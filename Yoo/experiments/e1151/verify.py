"""Rebuild classifications, physical metrics and paired budget intervals."""
import numpy as np
import pandas as pd
from blend import base, masked, ROOT, RAW, QS, FITS, PERIODS
from matched import TABLES, ARMS, BUDGETS

def metrics(t):
    return np.stack([t[...,0].sum(-1)/4,t[...,1].mean(-1),(t[...,1]>4).sum(-1)*15,
                     (t[...,2]>2).sum(-1)*15],axis=-1)

def check_scores(z,cutoffs):
    for j,t in enumerate(range(12,73,12)):
        nh=z['trace'][:,:,t-1,1].astype(np.float32)
        def position(key,value):
            ref=cutoffs[key][j]
            return (np.searchsorted(ref,value,'left')+np.searchsorted(ref,value,'right'))/(2*len(ref))
        mixed=(position('level',nh)+position('history',z['signals'][:,:,j]))/2
        np.testing.assert_array_equal(mixed,z['scores'][:,:,j])
        np.testing.assert_array_equal(mixed<=cutoffs['cuts'][:,j,None],z['actions'][:,:,j])

def replay(z,fit):
    env,floor,fb=base.setup()
    cal=masked.Calendar(env)
    env.dyn,_=base.previous.dynamics(env,fit)
    predictors=[base.REF.load_dynamics(env,s)[0] for s in base.OLD]
    rows=[(0,2,1),(2,5,3),(4,21,2)]
    qs,ds,ms=map(np.asarray,zip(*rows))
    ids=ds*5+ms
    env.reset([(z['day'][i],m) for i,m in zip(ds,ms)])
    for t in range(95):
        j=t//12-1
        if j in (0,3,5) and t%12==0:
            branch=base.scenario(env,np.arange(len(rows)))
            branch.x['frac'][:,t:]=env.x['frac'][:,t-1:t]
            for col in masked.FIELDS:
                branch.x['exo'][:,t+1:,col]=env.x['exo'][:,t:t+1,col]
            branch.x['exo'][:,t+1:,2:4]=cal.means[t+1:,2:4]
            signal=base.forecast(branch,np.arange(len(rows)),predictors,fb,floor)[1]
            np.testing.assert_allclose(signal,z['signals'][qs,ids,j],rtol=0,atol=1e-11)
        factor=np.where(z['actions'][qs,ids,j],.9,1.) if 0<=j<6 else 1.
        _,v=base.advance(env,fb,factor,floor)
        np.testing.assert_array_equal(v,z['trace'][qs,ids,t])

def audit():
    rng=np.random.default_rng(1121)
    periods=[]
    with np.load(RAW/'thresholds.npz') as ref:
        rank_samples=[]
        with np.load(ROOT/'e1112/train.npz') as z:
            nh=z['state'][:,1:,0].T
        for s in base.OLD:
            with np.load(ROOT/f'e1135/train_{s}.npz') as z:
                rank_samples.append(z['scores'][:,list(z['modes']).index('persist')])
        for j,l in enumerate(np.mean(rank_samples,axis=0)):
            training=np.stack([nh[j],l])
            p=((training[:,:,None]>training[:,None,:]).mean(-1)
               +.5*(training[:,:,None]==training[:,None,:]).mean(-1)).mean(0)
            np.testing.assert_allclose(np.percentile(p,QS),ref['cuts'][:,j],rtol=0,atol=1e-15)
        for period in PERIODS:
            fits=[]
            for fit in FITS:
                with np.load(RAW/f'{period}_{fit}.npz') as src,np.load(ROOT/f'e1139/{period}_{fit}.npz') as old:
                    z=dict(src)
                    days=z['day']
                    check_scores(z,ref)
                    if fit==FITS[0]:
                        replay(z,fit)
                    values=metrics(z['trace'])
                    np.testing.assert_array_equal(values,z['metrics'])
                    arms=list(zip(old['arm'],old['setting']))
                    ids=[arms.index(('B',0))]+[arms.index((name,q)) for name in ARMS[:-1] for q in QS]
                    fits.append(np.concatenate([metrics(old['trace'][ids]),values]).reshape(21,27,5,4))
            panel=np.mean(fits,axis=(0,3))
            offsets=days.astype('datetime64[D]').astype(int)
            lookup=dict(zip(offsets-offsets[0],range(27)))
            length=offsets[-1]-offsets[0]+1
            draws=[np.arange(27)]
            for _ in range(399):
                d=[(s+i)%length for s in rng.integers(length,size=(length+3)//4) for i in range(4)][:length]
                draws.append([lookup[t] for t in d if t in lookup])
            periods.append(np.stack([panel[:,ix].mean(1) for ix in draws]))
    table=pd.read_csv(TABLES/'contrasts.csv').set_index(['period','contrast','budget','metric'])
    for period,raw in zip(('equal_periods',*PERIODS),[np.mean(periods,axis=0),*periods]):
        for budget in BUDGETS:
            matched=[]
            for sample in raw:
                arms=[]
                for i in range(4):
                    curve=np.vstack([sample[0],sample[1+i*5:6+i*5]])
                    saving=100*(sample[0,0]-curve[:,0])/sample[0,0]
                    valid=np.flatnonzero(saving>=budget)
                    if valid.size:
                        h=valid[0]
                        frac=(budget-saving[h-1])/(saving[h]-saving[h-1])
                        arms.append(curve[h-1,1:]+frac*(curve[h,1:]-curve[h-1,1:]))
                    else:
                        arms.append(np.full(3,np.nan))
                matched.append(arms)
            values=np.array(matched)
            for i,a in enumerate(ARMS[:-1]):
                for k,m in enumerate(('nh','nh_minutes','do_minutes')):
                    dif=values[:,i,k]-values[:,-1,k]
                    finite=dif[1:][np.isfinite(dif[1:])]
                    ci=np.quantile(finite,[.025,.975]) if finite.size else [np.nan]*2
                    np.testing.assert_allclose(table.loc[(period,a+'-L',budget,m)].to_numpy(),
                                               [dif[0],*ci,len(finite)],atol=1e-10,equal_nan=True)
    print('30 fitted thresholds, 16 full decision panels, 6 complete paths, 18 branch scores and 54 matched contrasts verified')

if __name__=='__main__':
    audit()
