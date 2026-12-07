"""Fit fixed-threshold date classifiers, lock decisions, then evaluate closed-loop outcomes."""
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from paths import dates, env_for, experiment, here, out, per_day, worlds
sys.path.insert(0,str(here.parent/'e172'))
from train_frozen import factory

names=('raw','frozen','learned')
root=experiment.root


def outcomes(train):
    fit,evaluation=dates()
    days=fit if train else evaluation
    pair=[]
    for w in worlds:
        values=[]
        for a in 'AM':
            if train:
                path,key=out/f'{w}_{a}.npz','trace'
            elif a=='A':
                path,key=root/'e1252'/f'{w}.npz','A'
            else:
                path,key=root/'e1256'/f'{w}_M.npz','trace'
            with np.load(path) as z:
                np.testing.assert_array_equal(z['day'],days)
                values.append(per_day(z[key]))
        pair.append(values)
    return np.array(pair)  # world, A/M, date, air/NH4/DO


def labels(pair):
    delta=pair[:,1]-pair[:,0]
    return ((delta[:,:,0]<0)&(delta[:,:,1]<=0)&(delta[:,:,2]<=0)).all(0)


@torch.no_grad()
def features():
    experiment.initialize()
    fit,evaluation=dates()
    _,obs=env_for('v11',fit+evaluation)
    np.testing.assert_array_equal(obs,np.repeat(obs[::5],5,axis=0))
    obs=obs[::5].copy()
    for w in worlds:
        for a in 'AM':
            with np.load(out/f'{w}_{a}.npz') as z:
                np.testing.assert_array_equal(z['initial'],obs[:len(fit)])
    learned=experiment.policy
    frozen=factory('frozen',0,experiment.prep,experiment.base.common.config(66))
    frozen.load(root/'e172/main/frozen/seed_0/model_final')
    normalized=learned._t(learned.obs_normalizer(obs))
    embeddings=[agent.fixed_encoder.zs(normalized).detach().cpu().numpy() for agent in (frozen,learned)]
    assert embeddings[0].shape==embeddings[1].shape and not np.array_equal(*embeddings)
    return [obs,*embeddings]


def fit_lock():
    train_days,eval_days=dates()
    y=labels(outcomes(True))
    data=dict(train_days=train_days,eval_days=eval_days,y_train=y,names=names)
    for key,x in zip(names,features()):
        n=len(y)
        assert x.shape[0]==n+len(eval_days) and np.isfinite(x).all()
        scaler=StandardScaler().fit(x[:n])
        all_x=scaler.transform(x)
        if y.min()==y.max():
            scores=np.full(len(eval_days),float(y[0]))
        else:
            model=LogisticRegression(C=1.,solver='lbfgs',max_iter=2000).fit(all_x[:n],y)
            assert model.n_iter_.max()<2000
            scores=model.predict_proba(all_x[n:])[:,1]
            data[key+'_coef']=model.coef_
            data[key+'_intercept']=model.intercept_
        data.update({key+'_x':x,key+'_mean':scaler.mean_,key+'_scale':scaler.scale_,
                     key+'_p':scores,key+'_use_m':scores>=.5})
    with (out/'locked.npz').open('xb') as stream:
        np.savez_compressed(stream,**data)


def write_csv(filename,rows):
    with (out/filename).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate():
    with np.load(out/'locked.npz') as z:
        scores={name:z[name+'_p'] for name in names}
        days=z['eval_days']
        print('training positive dates',z['y_train'].sum(),'/',len(z['y_train']))
    scores.update(A=np.zeros(len(days)),M=np.ones(len(days)))
    pair=outcomes(False)
    y=labels(pair)
    pred=[dict(day=d,y=int(yi),**{k:v[i] for k,v in scores.items()}) for i,(d,yi) in enumerate(zip(days,y))]
    write_csv('predictions.csv',pred)
    rows=[]
    diagnostic=[]
    for period,sl in [('early',slice(16)),('late',slice(16,None))]:
        for name,p in scores.items():
            pos=p[sl]>=.5
            truth=y[sl]
            auc=roc_auc_score(truth,p[sl]) if truth.min()!=truth.max() else None
            diagnostic.append(dict(period=period,method=name,positive=int(truth.sum()),selected=int(pos.sum()),
                                   tp=int(sum(pos&truth)),fp=int(sum(pos&~truth)),fn=int(sum(~pos&truth)),
                                   tn=int(sum(~pos&~truth)),auc=auc))
            for world,data in zip(worlds,pair):
                def level(mask):
                    return np.where(mask[:,None],data[1,sl],data[0,sl]).mean(0)
                v=level(pos)
                for ref in (['A','raw','frozen'] if name=='learned' else ['A']):
                    b=level(scores[ref][sl]>=.5)
                    saved=100*(1-v[0]/b[0])
                    nh,do=v[1:]-b[1:]
                    rows.append(dict(period=period,world=world,method=name,ref=ref,air_m3=v[0],nh4_min=v[1],
                                     do_min=v[2],saved_pct=saved,delta_nh4=nh,delta_do=do,
                                     passed=bool(saved>=1 and nh<=0 and do<=0)))
    write_csv('scores.csv',rows)
    write_csv('diagnostics.csv',diagnostic)


if __name__=='__main__':
    if sys.argv[1]=='fit':
        fit_lock()
    elif sys.argv[1]=='score':
        evaluate()
    else:
        raise ValueError('Expected fit or score.')
