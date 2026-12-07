"""Compare conditional mean and median fits on identical design matrices."""
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor
from sklearn.model_selection import TimeSeriesSplit

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'e1292'))
from forecast import ROOT, inputs, flat

OUT = Path(os.getenv('E1293_OUT',ROOT/'e1293'))
DESIGNS = ('base','named','sorted')
ARMS = tuple(kind+'_'+name for name in DESIGNS for kind in ('ls','lad'))+('persistence','slope')
TARGETS = ('nh4','max_do')


def median_fit(x,y):
    return QuantileRegressor(quantile=.5, alpha=0, fit_intercept=False,
                             solver='highs-ds').fit(x,y).coef_


def smoke():
    x = np.ones((5,1))
    y = np.array([0.,1.,1.,2.,20.])
    np.testing.assert_allclose(median_fit(x,y),np.median(y))
    np.testing.assert_allclose(np.linalg.lstsq(x,y,rcond=None)[0],np.mean(y))


def run():
    with np.load(ROOT/'e1287/inputs.npz') as z:
        order = np.argsort(z['days'])
        days = z['days'][order]
        x,shares,now,actual,slope = inputs(z['state'][order],z['zone'][order])
    pred = np.full((len(ARMS),*actual.shape),np.nan)
    coefficients = {}
    for k,(train,test) in enumerate(TimeSeriesSplit(n_splits=3,test_size=9,gap=2).split(days)):
        train = train[train>0]
        base = x/np.maximum(np.sqrt((flat(x[train])**2).mean(0)),1e-8)
        scale = max(np.sqrt((shares[train]**2).mean()),1e-8)
        y = flat((actual-now)[train])
        for a,extra in enumerate((None,shares,np.sort(shares,axis=-1))):
            u = base if extra is None else np.concatenate((base,extra/scale),axis=-1)
            matrix = flat(u[train])
            _,s,vt = np.linalg.svd(matrix,full_matrices=False)
            keep = s>s[0]*1e-10
            basis = vt[keep].T*(np.sqrt(len(matrix))/s[keep])
            h = matrix@basis
            ls = np.linalg.lstsq(h,y,rcond=None)[0]
            lad = np.column_stack([median_fit(h,col) for col in y.T])
            for j,beta in enumerate((ls,lad)):
                w = basis@beta
                coefficients[f'w_{k}_{2*a+j}'] = w
                pred[2*a+j,test] = now[test]+u[test]@w
        pred[-2,test] = now[test]
        pred[-1,test] = now[test]+slope[test]
        print('finished fold',k,flush=True)
    result = pred[:,18:]
    assert result.shape == (8,27,91,2) and np.isfinite(result).all()
    OUT.mkdir(exist_ok=True)
    with (OUT/'predictions.npz').open('xb') as f:
        np.savez_compressed(f,days=days[18:],actual=actual[18:],now=now[18:],arms=ARMS,pred=result,**coefficients)
    summarize(result,actual[18:],now[18:],days[18:])


def summarize(pred,actual,now,days):
    err = pred-actual
    mae = np.abs(err).mean(2)
    rng = np.random.default_rng(0)
    ids = ((rng.integers(0,9,(3000,3,3))[...,None]+np.arange(3))%9+9*np.arange(3)[None,:,None,None]).reshape(3000,27)
    daily, contrasts, alarms = [],[],[]
    for j,target in enumerate(TARGETS):
        for i,arm in enumerate(ARMS):
            for d,day in enumerate(days):
                daily.append((target,arm,day,d//9,mae[i,d,j],np.sqrt(np.mean(err[i,d,:,j]**2))))
            threshold = (4,2)[j]
            eligible = now[...,j]<=threshold
            truth = (actual[...,j]>threshold)[eligible]
            alarm = (pred[i,...,j]>threshold)[eligible]
            alarms.append((target,arm,truth.size,truth.sum(),(truth&alarm).sum(),(~truth&alarm).sum()))
        for ref in ['ls_named','persistence','lad_sorted']+(['slope'] if j==0 else []):
            delta = mae[3,:,j]-mae[ARMS.index(ref),:,j]
            low,high = np.quantile(delta[ids].mean(1),[.025,.975])
            contrasts.append((target,ref,delta.mean(),low,high,high<0))
    for name,rows,columns in [('daily',daily,'target arm day fold mae rmse'),
                              ('contrasts',contrasts,'target reference difference lo hi below_zero'),
                              ('alarms',alarms,'target arm eligible positives tp fp')]:
        df = pd.DataFrame(rows,columns=columns.split())
        df.to_csv(OUT/(name+'.csv'),index=False,mode='x')
        if name=='contrasts': print(df.round(7).to_string(index=False))
    print('MAE',mae.mean(1).round(7),'pooled RMSE',np.sqrt((err**2).mean((1,2))).round(7),sep='\n')


if __name__=='__main__':
    smoke()
    if sys.argv[1:]!=['smoke']:
        run()
