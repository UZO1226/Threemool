"""Frozen forward-date rankings of isolated aeration reductions."""
import os
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1149'))
from branch import initialize, masked, base, TIMES, EVAL
sys.path.insert(0,str(HERE.parent/'e1147'))
from predict_shares import recorded_data, features

RAW = Path(os.getenv('E1150_OUT',base.ROOT/'e1150'))
PREDICTORS = ('last','forest','recorded')


def save(name, **values):
    RAW.mkdir(exist_ok=True,parents=True)
    tmp = RAW/(name+'.part.npz')
    np.savez_compressed(tmp,**values)
    tmp.replace(RAW/(name+'.npz'))


def setup_inputs():
    env,_,_=base.setup()
    with np.load(base.ROOT/'e1132/fit_113101.npz') as src:
        train=src['train_days']
        days=np.concatenate([src['held_days'],src['dev_raw_days']])
    np.testing.assert_array_equal(train,masked.Calendar(env).days)
    assert len(days)==54 and (days[1:]>days[:-1]).all() and train[-1]<days[0]
    x,y=recorded_data(env.day_data,train)
    forest=RandomForestRegressor(n_estimators=128,min_samples_leaf=10,max_features=.7,
                                 random_state=1147,n_jobs=1)
    forest.fit(x.reshape(-1,x.shape[-1]),y.reshape(-1,60))
    xnew=np.array([features(env.day_data[d],t,env.day_data[d]['state'][t]) for d in days for t in TIMES])
    shares=forest.predict(xnew).reshape(54,6,12,5)
    np.testing.assert_allclose(shares.sum(-1),1,atol=1e-9,rtol=0)
    env.reset([(d,0) for d in days])
    observations=[]
    for t in TIMES:
        initialize(env,t)
        obs=env.obs()
        hist=env.x['state'][:,[t-1,t-4],0].astype(obs.dtype)
        observations.append(np.column_stack([obs,obs[:,0,None]-hist]))
    states=np.stack(observations,axis=1)
    fb=base.REF
    models=fb.bank()
    priorities=[]
    with np.load(fb.OUT/'calibration.npz') as ref:
        np.testing.assert_array_equal(train,ref['day'])
        for mode in ('feasibility','head'):
            sig=fb.signals(models[mode],states).reshape(54,6,32)
            priorities.append([fb.decision_score(mode,states[:,j],sig[:,j],ref,j) for j in range(6)])
    save('inputs',train=train,day=days,shares=shares,states=states,priorities=priorities)


def run(fit):
    env,floor,fb=base.setup()
    calendar=masked.Calendar(env)
    with np.load(RAW/'inputs.npz') as src:
        days=src['day']
        shares=src['shares']
    target=fit in EVAL
    loader=base.previous.dynamics if target else base.REF.load_dynamics
    model,digest=loader(env,fit)
    members=np.arange(5 if target else 4)
    env.reset([(d,m) for d in days for m in members])
    ids=np.arange(len(env.state))
    data=[]
    for j,t in enumerate(TIMES):
        initialize(env,t)
        branches=[env]
        if not target:
            persist=masked.prepare_branch(env,ids,'persist',calendar)
            predicted=base.scenario(persist,ids)
            oracle=base.scenario(persist,ids)
            predicted.x['frac'][:,t:t+12]=np.repeat(shares[:,j],len(members),axis=0)
            oracle.x['frac'][:,t:t+12]=env.x['frac'][:,t:t+12]
            branches=[persist,predicted,oracle]
        data.append([base.forecast(b,ids,[model],fb,floor)[1]/5 for b in branches])
    values=np.array(data).reshape(6,len(branches),54,len(members))
    assert np.isfinite(values).all()
    save(f'fit_{fit}',values=values,day=days,member=members,digest=digest,
         modes=['target'] if target else PREDICTORS)
    print('completed',fit,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        setup_inputs()
    else:
        fit=int(sys.argv[1])
        assert fit in base.OLD+EVAL
        run(fit)
