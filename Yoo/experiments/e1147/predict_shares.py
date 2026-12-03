"""Forecast the 12 future zonal shares at a decision using only available inputs."""
import os
from pathlib import Path
import sys
import numpy as np
from sklearn.ensemble import RandomForestRegressor

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1135'))
import masked

base=masked.base
OUT=Path(os.getenv('E1147_OUT',base.ROOT/'e1147'))
TIMES=np.arange(12,73,12)
EXO=[0,1,2,3,4]


def features(data,t,state):
    return np.concatenate([state,data['exo'][t,EXO],data['frac'][t-4:t].ravel()])


def recorded_data(day_data,days):
    starts=range(4,85)
    x=[]; y=[]
    for day in days:
        d=day_data[day]
        x.append([features(d,t,d['state'][t]) for t in starts])
        y.append([d['frac'][t:t+12] for t in starts])
    return np.array(x),np.array(y)


def fit_forecasts():
    env,_,_=base.setup()
    with np.load(base.ROOT/'e1112/train.npz') as src:
        days=src['day']
        np.testing.assert_array_equal(src['member'],np.arange(4))
        states=src['state'][:,1:,:5].reshape(81,4,6,5)
    x,y=recorded_data(env.day_data,days)
    # Mutate a private copy and verify the first row of the forecast neither
    # reads current air allocation nor future exogenous and state measurements.
    d=env.day_data[days[0]]
    for t in TIMES:
        poison={k:v.copy() for k,v in d.items()}
        poison['frac'][t:]+=3
        poison['state'][t+1:]+=4
        poison['exo'][t+1:]+=2
        np.testing.assert_array_equal(features(poison,t,poison['state'][t]),x[0,t-4])
    frac=np.stack([env.day_data[day]['frac'] for day in days])
    measured=y[:,TIMES-4]
    predicted=np.empty_like(measured)
    linear=np.empty_like(measured)
    paths=np.empty((81,4,6,12,5))
    for held in np.array_split(np.arange(81),3):
        train=np.setdiff1d(np.arange(81),held)
        assert len(train)==54 and not set(days[train]) & set(days[held])
        rf=RandomForestRegressor(n_estimators=128,min_samples_leaf=10,max_features=.7,
                                 bootstrap=True,random_state=1147,n_jobs=1)
        rf.fit(x[train].reshape(-1,x.shape[-1]),y[train].reshape(-1,60))
        predicted[held]=rf.predict(x[held][:,TIMES-4].reshape(-1,x.shape[-1])).reshape(27,6,12,5)
        sim_x=np.array([features(env.day_data[days[i]],t,states[i,m,j])
                        for i in held for m in range(4) for j,t in enumerate(TIMES)])
        paths[held]=rf.predict(sim_x).reshape(27,4,6,12,5)
        avg=frac[train].mean(0)
        delta=frac-avg
        for j,t in enumerate(TIMES):
            prev=delta[train,t-1]
            slopes=(prev[:,None]*delta[train,t:t+12]).sum(0)/(prev**2).sum(0)
            linear[held,j]=avg[t:t+12]+delta[held,t-1,None]*slopes
    for pred in (paths,predicted):
        assert np.isfinite(pred).all() and pred.min()>=0
        np.testing.assert_allclose(pred.sum(-1),1,rtol=0,atol=1e-8)
    OUT.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(OUT/'predictions.part.npz',day=days,state=states,forest=predicted,
                        linear=linear,observed=measured,last=frac[:,TIMES-1],paths=paths)
    (OUT/'predictions.part.npz').replace(OUT/'predictions.npz')
    print('3 forests, 54 dates each, disjoint 27-day forecasts verified',flush=True)


def evaluate(fit):
    env,floor,fb=base.setup()
    cal=masked.Calendar(env)
    model,digest=base.REF.load_dynamics(env,fit)
    with np.load(OUT/'predictions.npz') as src:
        np.testing.assert_array_equal(src['day'],cal.days)
        paths=src['paths'].reshape(324,6,12,5)
        states=src['state'].reshape(324,6,5)
    env.reset([(d,m) for d in cal.days for m in cal.members])
    ids=np.arange(324)
    scores=[]
    for j,t in enumerate(TIMES):
        for _ in range(12):
            base.advance(env,fb,1.,floor)
        assert env.t==t
        np.testing.assert_array_equal(env.obs()[:,:5],states[:,j])
        branch=masked.prepare_branch(env,ids,'persist',cal)
        branch.x['frac'][:,t:t+12]=paths[:,j]
        np.testing.assert_array_equal(branch.x['frac'][:,t+12:],
                                      np.broadcast_to(env.x['frac'][:,t-1:t],branch.x['frac'][:,t+12:].shape))
        scores.append(base.forecast(branch,ids,[model],fb,floor)[1])
    tmp=OUT/f'fit_{fit}.part.npz'
    np.savez_compressed(tmp,day=cal.days,scores=scores,digest=digest)
    tmp.replace(OUT/f'fit_{fit}.npz')
    print('completed',fit,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='fit':
        fit_forecasts()
    else:
        seed=int(sys.argv[1])
        assert seed in base.OLD
        evaluate(seed)
