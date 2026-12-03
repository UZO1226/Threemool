"""Audit allocation error on the same inputs used to score simulated reductions."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from predict_shares import base,recorded_data,TIMES

HERE=Path(__file__).resolve().parent


def forest():
    return RandomForestRegressor(n_estimators=128,min_samples_leaf=10,max_features=.7,
                                 bootstrap=True,random_state=1147,n_jobs=1)


def refit_without_state(env,days,original=None):
    x,y=recorded_data(env.day_data,days)
    predictions=np.empty_like(y[:,TIMES-4])
    importance=[]
    for held in np.array_split(np.arange(81),3):
        train=np.setdiff1d(np.arange(81),held)
        X=x[train].reshape(-1,x.shape[-1])
        Y=y[train].reshape(-1,60)
        test=x[held][:,TIMES-4].reshape(-1,x.shape[-1])
        if original is not None:
            model=forest().fit(X,Y)
            np.testing.assert_allclose(model.predict(test).reshape(27,6,12,5),original[held],atol=1e-15,rtol=0)
            importance.append(model.feature_importances_)
        model=forest().fit(X[:,5:],Y)
        predictions[held]=model.predict(test[:,5:]).reshape(27,6,12,5)
    return predictions,importance


def audit():
    env,_,_=base.setup()
    with np.load(base.ROOT/'e1147/predictions.npz') as z:
        days=z['day']; obs=z['observed']; sim=z['paths']; measured=z['forest']
        state=z['state'].mean(1)
        last=z['last'][:,:,None]
    omit,importance=refit_without_state(env,days,measured)
    sense=np.stack([env.day_data[d]['state'][TIMES] for d in days])
    diff=state-sense
    imp=np.mean(importance,axis=0)
    print('state, exo and lag importance',imp[:5].sum(),imp[5:10].sum(),imp[10:].sum())
    print('NH4 correlation, RMSE, measured SD',np.corrcoef(state[...,0].ravel(),sense[...,0].ravel())[0,1],
          np.sqrt(np.mean(diff[...,0]**2)),sense[...,0].std())
    print('stage NH4 RMSE',np.sqrt(np.mean(diff[...,0]**2,axis=0)))
    starts=np.random.default_rng(1121).integers(81,size=(399,21,1))
    draws=np.vstack([np.arange(81),((starts+np.arange(4))%81).reshape(399,-1)[:,:81]])
    errors={k:np.square(p-obs).sum(-1) for k,p in [('last',last),('measured',measured),('omit_state',omit)]}
    errors['simulated']=np.square(sim-obs[:,None]).sum(-1).mean(1)
    b=errors['last'].mean((1,2))
    rows=[]
    for k,v in errors.items():
        daily=v.mean((1,2))
        skill=100*(1-daily[draws].mean(1)/b[draws].mean(1))
        folds=[100*(1-daily[ix].mean()/b[ix].mean()) for ix in np.array_split(np.arange(81),3)]
        rows.append([k,daily.mean(),skill[0],*np.percentile(skill[1:],[2.5,97.5]),*folds])
    pd.DataFrame(rows,columns=['inputs','mse','reduction','lo','hi','fold1','fold2','fold3']).to_csv(HERE/'review_errors.csv',index=False)

if __name__=='__main__':
    audit()
