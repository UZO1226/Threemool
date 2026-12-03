"""Reconstruct each policy outcome and enumerate feasible segment vertices."""
import json
import numpy as np
import pandas as pd
from cross_blend import ROOT, RAW, TABLES, FITS, QS, base, forecast

LIMIT=np.array([.05,1860/432,720/432])


def maximum(curves):
    # Check each endpoint and all plane crossings independently of interval clipping.
    points=np.concatenate([np.zeros((len(curves),1,4)),curves],axis=1)
    first,step=points[:,:-1],np.diff(points,axis=1)
    times=[np.zeros(first.shape[:2]),np.ones(first.shape[:2])]
    for k,limit in enumerate(LIMIT,1):
        times.append(np.divide(limit-first[:,:,k],step[:,:,k],
                               out=np.full(first.shape[:2],-1.),where=step[:,:,k]!=0))
    possible=[]
    for t in times:
        v=first+t[:,:,None]*step
        ok=(t>=0)&(t<=1)&(v[:,:,1:]<=LIMIT+1e-13).all(-1)
        possible.append(np.where(ok,v[:,:,0],-np.inf))
    return np.max(possible,axis=(0,2))


def reconstruct():
    fits=[]
    for fit in FITS:
        with np.load(ROOT/f'e1143/fit_{fit}.npz') as lib,np.load(ROOT/f'e1144/controls_{fit}.npz') as ctrl:
            library=lib['metrics']
            dates=lib['day']
            n=ctrl['curves']
            folds=[]
            for fold,held in enumerate(np.array_split(np.arange(81),3)):
                ix=(held[:,None]*5+np.arange(5)).ravel()
                arms=[n[fold][:,held].mean(2)]
                for path in (ROOT/f'e1145/eval_{fit}_{fold}_persist.npz',RAW/f'eval_{fit}_{fold}.npz'):
                    with np.load(path) as z:
                        np.testing.assert_array_equal(dates[held],z['day'])
                        v=library[z['codes'],ix]
                        np.testing.assert_array_equal(z['metrics'],v)
                        arms.append(v.reshape(5,27,5,4).mean(2))
                folds.append(np.concatenate(arms))
        fits.append(np.concatenate(folds,axis=1))
    return np.mean(fits,axis=0)


def verify_actions():
    env,floor,fb=base.setup()
    fit=FITS[0]
    env.dyn,_=base.previous.dynamics(env,fit)
    models=[base.REF.load_dynamics(env,k)[0] for k in base.OLD]
    checks=0
    for fold in range(3):
        with np.load(RAW/f'cal_{fold}.npz') as ref,np.load(RAW/f'eval_{fit}_{fold}.npz') as z:
            train,days=ref['train'],ref['held']
            assert len(set(train)&set(days))==0
            episodes=[(d,m) for d in days for m in range(5)]
            obs=env.reset(episodes*len(QS))
            codes=z['codes']
            signal=z['signals']
            cal=forecast.Calendar(env,train)
            for t in range(95):
                j=t//12-1
                if 0<=j<6 and t%12==0:
                    def pct(values,sample):
                        return (np.searchsorted(sample,values,'right')+np.searchsorted(sample,values,'left'))/(2*len(sample))
                    score=(pct(obs[:,0].reshape(codes.shape),ref['level'][j])+pct(signal[:,:,j],ref['history'][j]))/2
                    np.testing.assert_array_equal(score<=ref['cuts'][:,j,None],(codes&(1<<j))!=0)
                    if j in (1,4):
                        ids=np.array([3,175,412])
                        direct=forecast.masked.daily_score(env,ids,'persist',cal,models,fb,floor)
                        np.testing.assert_allclose(direct,signal[:,:,j].ravel()[ids],atol=1e-12,rtol=0)
                        checks+=len(ids)
                factor=np.where(codes.ravel()&(1<<j),.9,1.) if 0<=j<6 else 1.
                obs,_=base.advance(env,fb,factor,floor)
    return checks


def main():
    panel=reconstruct()
    table=pd.read_csv(TABLES/'capacity.csv',dtype={'block':str}).set_index(['block','arm'])
    matched=pd.read_csv(TABLES/'matched.csv',dtype={'block':str}).set_index(['block','contrast','budget','metric'])
    for label,ids in [('all',np.arange(81)),*[(str(i+1),v) for i,v in enumerate(np.array_split(np.arange(81),3))]]:
        rng=np.random.default_rng(1121)
        n=len(ids)
        draws=[ids]
        for _ in range(399):
            seq=[(s+k)%n for s in rng.integers(n,size=(n+3)//4) for k in range(4)][:n]
            draws.append(ids[seq])
        means=np.stack([panel[:,ix].mean(1) for ix in draws])
        delta=means-means[:,:1]
        delta[:,:,0]=-100*delta[:,:,0]/means[:,0:1,0]
        vals={a:maximum(delta[:,1+5*i:6+5*i]) for i,a in enumerate(('N','P','L'))}
        for ref in ('N','P'):
            vals['L-'+ref]=vals['L']-vals[ref]
        for budget in (1.,1.5):
            points=[]
            for d in delta:
                arms=[]
                for i in range(3):
                    curve=np.vstack([np.zeros(4),d[1+5*i:6+5*i]])
                    crossings=np.flatnonzero(curve[:,0]>=budget)
                    if not crossings.size:
                        arms.append(np.full(3,np.nan))
                        continue
                    j=crossings[0]
                    a,b=curve[j-1],curve[j]
                    arms.append(a[1:]+(budget-a[0])/(b[0]-a[0])*(b[1:]-a[1:]))
                points.append(arms)
            points=np.array(points)
            for i,ref in enumerate(('N','P')):
                for k,metric in enumerate(('nh','nh_minutes','do_minutes')):
                    d=points[:,i,k]-points[:,2,k]
                    draw=d[1:][np.isfinite(d[1:])]
                    ci=np.percentile(draw,[2.5,97.5]) if len(draw) else [np.nan,np.nan]
                    np.testing.assert_allclose(matched.loc[(label,ref+'-L',budget,metric)].to_numpy(),
                                               [d[0],*ci,len(draw)],atol=1e-10,equal_nan=True)
        for arm,v in vals.items():
            np.testing.assert_allclose(table.loc[(label,arm)].to_numpy(),[v[0],*np.percentile(v[1:],[2.5,97.5]),399],atol=1e-10)
    val=table.loc[('all','L-N')]
    assert json.loads((TABLES/'verdict.json').read_text())['passed']==bool(val.point>0 and val.lo>0)
    count=verify_actions()
    print(f'24 fold-fit outcome arrays matched the schedule library; 20 capacity rows, 48 fixed-budget contrasts and 399 paired draws reanalyzed; {count} look-ahead scores replayed across 3 folds')


if __name__=='__main__':
    main()
