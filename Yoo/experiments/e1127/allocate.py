"""Price the daily rule with one dynamics group and score on the other."""
from pathlib import Path
import argparse
import importlib.util
import os

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=Path('/home/jio/fcsrl_src/results')
OUT=Path(os.environ.get('E1127_OUT',ROOT/'e1127'))
FITS=(198,1,2,3,4,5,6)
GROUPS=(np.arange(4),np.arange(4,7))
BUDGETS=np.arange(1.,10.1,.5)
spec=importlib.util.spec_from_file_location('e1121report',HERE.parent/'e1121/report.py')
ref=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)


def load_daily(period):
    table=pd.read_pickle(ROOT/'e139/main/prefix108/prepared/data.pkl')['data']
    with np.load(ROOT/'e1112/train.npz') as z:
        train=z['day']
    assert len(train)==len(set(train))==81
    cutoff=np.median([table.loc[str(day)].nh4.iloc[0] for day in train])
    metrics=[]
    for fit in FITS:
        with np.load(ROOT/f'e1126/{period}_{fit}.npz') as z:
            ix=np.flatnonzero(z['last'])
            arms=z['arm'][ix]
            dates=z['day']
            if metrics:np.testing.assert_array_equal(dates,prior_dates)
            prior_dates=dates
            flow,nh,do=z['trace'][ix].transpose(3,0,1,2)
            air=flow.sum(-1)*.25
            floor=np.isclose(flow,z['bound'][ix],rtol=0,atol=1e-8)
            run=np.zeros(floor.shape[:2],int)
            peak=run.copy()
            for step in floor.transpose(2,0,1):
                run=np.where(step,run+1,0)
                peak=np.maximum(peak,run)
            over=peak>z['record_longest'].max()
            deep=np.broadcast_to(arms[:,None]=='L',air.shape)
            metric=np.stack([air[0]-air,nh.mean(-1)-nh[0].mean(-1),
                15*((nh>4).sum(-1)-(nh[0]>4).sum(-1)),
                15*((do>2).sum(-1)-(do[0]>2).sum(-1)),over,deep,over&deep,
                np.broadcast_to(air[0],air.shape)],axis=-1)
            metrics.append(metric.reshape(len(ix),len(dates),5,8).mean(2).transpose(1,0,2))
    assert not set(dates)&set(train)
    morning=np.array([table.loc[str(day)].nh4.iloc[0] for day in dates])
    np.testing.assert_array_equal(arms,['B']+['N']*5+['L']*5)
    return np.stack(metrics),dates,morning,cutoff


def selection_path(plan):
    # Input is planning group by day by rule by [saved volume, increase in NH4].
    intersections=[]
    for i in range(plan.shape[2]):
        for j in range(i):
            diff=plan[:,:,i]-plan[:,:,j]
            keep=diff[...,0]!=0
            intersections.extend(diff[...,1][keep]/diff[...,0][keep])
    switches=np.unique(intersections)
    if len(switches):
        prices=np.r_[switches[0]-max(1.,abs(switches[0])),
                     switches[:-1]/2+switches[1:]/2,
                     switches[-1]+max(1.,abs(switches[-1]))]
    else:
        prices=[0.]
    choices=[np.zeros(plan.shape[:2],int)]
    kept=[np.nan]
    for price in prices:
        pick=np.argmin(plan[...,1]-price*plan[...,0],axis=-1)
        if not np.array_equal(choices[-1],pick):
            choices.append(pick)
            kept.append(price)
    return np.stack(choices),np.array(kept)


def cross_curve(fits):
    means=np.stack([fits[g].mean(0) for g in GROUPS])
    selected,prices=selection_path(means[...,:2])
    days=np.arange(fits.shape[1])
    value=sum(len(GROUPS[1-i])*means[1-i][days,selected[:,i]] for i in range(2))/len(FITS)
    return value,selected,prices


def mix(curve,budget,ordered):
    """Each bootstrap row has its own realized budgets and outcome vector."""
    n,points,fields=curve.shape
    best=np.full((n,fields),np.nan)
    a,b=np.triu_indices(points,1)
    if ordered:a,b=np.arange(points-1),np.arange(1,points)
    for i,j in zip(a,b):
        left,right=curve[:,i],curve[:,j]
        x0,x1=left[:,0],right[:,0]
        good=(x0<budget)&(budget<=x1)
        if not ordered:good|=(x1<budget)&(budget<=x0)
        if ordered:good&=~np.isfinite(best[:,0])
        ids=np.flatnonzero(good)
        t=(budget-x0[ids])/(x1[ids]-x0[ids])
        val=left[ids]+t[:,None]*(right[ids]-left[ids])
        if not ordered:
            improve=~np.isfinite(best[ids,1])|(val[:,1]<best[ids,1])
            ids,val=ids[improve],val[improve]
        best[ids]=val
    if not ordered:
        for p in range(points):
            val=curve[:,p]
            take=(val[:,0]==budget)&(~np.isfinite(best[:,1])|(val[:,1]<best[:,1]))
            best[take]=val[take]
    return best


def aggregate(weights,daily):
    totals=np.einsum('wd,pdk->wpk',weights,daily)
    totals[:,:,0]*=100/totals[:,:,7]
    return totals


def smoke():
    from scipy.optimize import linprog
    rng=np.random.default_rng(127)
    plan=rng.normal(size=(2,4,5,2))
    p,prices=selection_path(plan)
    for group in range(2):
        scores=plan[group]
        for ix,price in enumerate(prices[1:],1):
            obj=scores[...,1]-price*scores[...,0]
            np.testing.assert_allclose(obj[np.arange(4),p[ix,group]],obj.min(1))
    curve=rng.normal(size=(2,7,4))
    curve[:,0]=0;curve[:,1,0]=3.
    got=mix(curve,1.5,False)
    for i,row in enumerate(curve):
        result=linprog(row[:,1],A_eq=np.stack([np.ones(7),row[:,0]]),b_eq=[1,1.5],bounds=(0,None))
        np.testing.assert_allclose(got[i,1],result.fun)
    print('switch choices and fixed-mixture linear programming verified')


def analyze():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[];gains=[];limits=[]
    names=['saved_pct','nh','nh_minutes','do_minutes','over_fraction','deep_fraction','deep_over_joint']
    original=pd.read_csv(HERE.parent/'e1126/matched.csv')
    for period in ('held','dev_raw'):
        v,dates,morning,threshold=load_daily(period)
        weights=ref.weights(dates)
        for menu,n in [('N',6),('NL',11)]:
            data=v[:,:,:n]
            mean=data.mean(0)
            fixed=mean.transpose(1,0,2)
            low=morning<=threshold
            day=np.arange(len(dates))
            am=np.stack([mean[:,0]]+[mean[day,np.where(low,q+(5 if menu=='NL' else 0),q if menu=='NL' else 0)] for q in range(1,6)])
            cross,picks,prices=cross_curve(data)
            np.savez_compressed(OUT/f'{period}_{menu}.npz',fit=np.array(FITS),day=dates,
                morning=morning,threshold=threshold,values=data,selection=picks,prices=prices,
                cross=cross,morning_curve=am)
            curves={k:aggregate(weights,d) for k,d in [('fixed',fixed),('morning',am),('cross',cross)]}
            for budget in BUDGETS:
                values={}
                for name,curve in curves.items():
                    val=values[name]=mix(curve,budget,name=='cross')
                    passed=bool(np.isfinite(val[0,0]) and np.all(val[0,1:4]<=ref.LIMIT))
                    limits.append([period,menu,name,budget,passed,*ref.summary(val[:,1])])
                    deep_share=np.divide(val[:,6],val[:,5],out=np.full(len(val),np.nan),where=val[:,5]>0)
                    for metric,col in zip(names+['over_given_deep'],[*val[:,:7].T,deep_share]):
                        rows.append([period,menu,name,budget,metric,*ref.summary(col)])
                for name in ['cross','morning']:
                    gain=values['fixed'][:,1]-values[name][:,1]
                    gains.append([period,menu,name,budget,*ref.summary(gain)])
                for arm,idx in [('N',[0,1,2,3,4,5])]+([('L',[0,6,7,8,9,10])] if menu=='NL' else []):
                    val=mix(curves['fixed'][:,idx],budget,True)
                    old=original[(original.period==period)&original['last']&(original.arm==arm)&(original.budget==budget)]
                    for i,metric in enumerate(ref.METRICS):
                        np.testing.assert_allclose(ref.summary(val[:,i]),old[old.metric==metric][['point','lo','hi','draws']].iloc[0].to_numpy(float),equal_nan=True,atol=1e-9)
        print(period,'morning threshold',threshold,'low days',low.sum(),flush=True)
    stat=['point','lo','hi','draws']
    for name,result,cols in [('matched',rows,['metric',*stat]),('gains',gains,stat),('limits',limits,['pass',*stat])]:
        pd.DataFrame(result,columns=['period','menu','method','budget',*cols]).to_csv(HERE/f'{name}.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.smoke:smoke()
    else:analyze()
