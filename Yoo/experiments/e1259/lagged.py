"""Select a whole-day operating point using the preceding calendar day's plant record."""
import csv
from datetime import date, timedelta
from pathlib import Path
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'e1258'))
import probe
from paths import ABAC, dates, env_for, experiment, mean_target, worlds

root=experiment.root
out=Path(os.getenv('E1259_OUT',root/'e1259'))
sources=('raw','frozen','learned')
main='learned_history'


def yesterday(day):
    return (date.fromisoformat(str(day))-timedelta(days=1)).isoformat()


def lag(record):
    state=record['state']
    air=np.asarray(record['air'])
    assert state.shape==(96,5) and air.shape==(96,)
    values=[15*(state[1:,0]>4).sum(),15*(state[1:,2:].max(1)>2).sum(),.25*air[:-1].sum()]
    assert np.isfinite(values).all()
    return values


def write(filename,rows):
    with (out/filename).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def predict(x,y,train,test):
    assert len(train) and len(test)
    if len(np.unique(y[train]))<2:
        return np.full(len(test),float(y[train][0]))
    scaler=StandardScaler().fit(x[train])
    classifier=LogisticRegression(C=1,max_iter=2000).fit(scaler.transform(x[train]),y[train])
    assert classifier.n_iter_[0]<2000
    return classifier.predict_proba(scaler.transform(x[test]))[:,1]


def auc(y,p):
    return roc_auc_score(y,p) if len(np.unique(y))==2 else None


def fit():
    out.mkdir(exist_ok=False,parents=True)
    train,ev=dates()
    all_dates=train+ev
    allowed=set(all_dates)
    idx=np.array([i for i,d in enumerate(all_dates) if yesterday(d) in allowed])
    day=np.array(all_dates)[idx]
    n=sum(idx<len(train))
    _,records=experiment.load_development(None)
    history=np.array([lag(records[yesterday(d)]) for d in day])
    assert max(day[:n])<min(day[n:])
    data={'history':history}
    with np.load(root/'e1258/locked.npz') as old:
        np.testing.assert_array_equal(old['train_days'],train)
        np.testing.assert_array_equal(old['eval_days'],ev)
        for name in sources:
            x=old[name+'_x'][idx]
            data[name]=x
            data[name+'_history']=np.column_stack((x,history))
    y=probe.labels(probe.outcomes(True))[idx[:n]]
    test=np.arange(n,len(day))
    saved=dict(days=day,source_index=idx,train_size=n,y_train=y,history=history,names=list(data))
    folds=np.array_split(np.arange(n),5)
    cvrows=[]
    metrics=[]
    for name,x in data.items():
        saved[name+'_p']=predict(x,y,np.arange(n),test)
        oof=np.full(n,np.nan)
        for k,val in enumerate(folds[1:],1):
            cutoff=yesterday(day[val[0]])
            earlier=np.flatnonzero(day[:n]<cutoff)
            assert max(day[earlier])<cutoff
            oof[val]=predict(x,y,earlier,val)
            for i in val:
                cvrows.append(dict(method=name,fold=k,day=day[i],train_end=max(day[earlier]),truth=int(y[i]),p=oof[i]))
            metrics.append(dict(method=name,fold=str(k),n=len(val),positive=int(sum(y[val])),auc=auc(y[val],oof[val])))
        used=np.isfinite(oof)
        metrics.append(dict(method=name,fold='pooled',n=int(used.sum()),positive=int(y[used].sum()),auc=auc(y[used],oof[used])))
    write('forward.csv',cvrows)
    write('cv.csv',metrics)
    with (out/'locked.npz').open('xb') as f:
        np.savez_compressed(f,**saved)


def score():
    with np.load(out/'locked.npz') as z:
        n=int(z['train_size'])
        day=z['days'][n:]
        ix=z['source_index'][n:]-len(dates()[0])
        prob={k:z[k+'_p'] for k in z['names']}
    prob.update(A=np.zeros(len(day)),M=np.ones(len(day)))
    pair=probe.outcomes(False)[:,:,ix]
    truth=probe.labels(pair)
    write('predictions.csv',[dict(day=d,previous=yesterday(d),positive=int(truth[i]),**{k:v[i] for k,v in prob.items()}) for i,d in enumerate(day)])
    rows=[]
    for period,mask in [('early',ix<16),('late',ix>=16)]:
        for w,t in zip(worlds,pair):
            def level(k):
                return np.where((prob[k][mask]>=.5)[:,None],t[1,mask],t[0,mask]).mean(0)
            for name,p in prob.items():
                cur=level(name)
                refs=['A','learned','raw_history','frozen_history'] if name==main else ['A']
                for ref in refs:
                    base=level(ref)
                    saved=100*(1-cur[0]/base[0])
                    nh,do=cur[1:]-base[1:]
                    rows.append(dict(period=period,world=w,method=name,ref=ref,n=int(mask.sum()),
                                     chosen=int(sum(p[mask]>=.5)),saved=saved,nh_delta=nh,do_delta=do,
                                     passed=bool(saved>=1 and nh<=0 and do<=0)))
    write('scores.csv',rows)


def replay(w):
    with np.load(out/'locked.npz') as z:
        n=int(z['train_size'])
        selected=list(z['days'][n:])
        use_m=z[main+'_p']>=.5
        ix=z['source_index'][n:]-len(dates()[0])
    experiment.initialize()
    env,obs=env_for(w,selected)
    pi=ABAC(env,3.2,4000.,1600.)
    pi.sp=np.repeat(np.where(use_m,mean_target,3.2),5)
    guard=experiment.ctl.brake(experiment.shield_model)
    steps=[]
    for _ in range(env.T):
        action,_=guard(obs,pi(obs),env)
        obs,_,_,done,info=env.step(action)
        steps.append(np.column_stack((info['air'],env.state[:,0],env.state[:,2:].max(1))))
    actual=np.stack(steps,axis=1)
    with np.load(root/'e1252'/f'{w}.npz') as a,np.load(root/'e1256'/f'{w}_M.npz') as m:
        ref=np.where(use_m[:,None,None,None],m['trace'][:,:,:3].reshape(33,5,95,3)[ix],a['A'].reshape(33,5,95,3)[ix])
    assert done
    np.testing.assert_allclose(actual,ref.reshape(actual.shape),rtol=0,atol=1e-6)
    np.savez_compressed(out/f'{w}.npz',trace=actual,days=selected,use_m=use_m)
    print(w,'replay maximum absolute difference',abs(actual-ref.reshape(actual.shape)).max(),flush=True)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='fit':
        fit()
    elif mode=='score':
        score()
    elif mode in worlds:
        replay(mode)
    else:
        raise ValueError(mode)
