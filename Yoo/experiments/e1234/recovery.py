"""Read out one-hour return below the NH4 threshold during recorded operation."""
import json
import os
from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1232'))
from distill import Features, allowed_days, old

OUT = Path(os.environ.get('E1234_OUT',old.root/'e1234'))
START = np.arange(4,91)


def samples():
    days = np.array(allowed_days())
    with np.load(old.root/'e1212/v11_observations.npz') as z:
        np.testing.assert_array_equal(z['days'],days)
        all_obs = z['real'].reshape(33,5,95,13)
        np.testing.assert_equal(all_obs,np.broadcast_to(all_obs[:,:1],all_obs.shape))
        obs = all_obs[:,0].copy()
    norm = json.loads((old.WORLDS['past148']/'normalizer.json').read_text())
    obs[:,:,9] = norm['mean'][9]
    nh = obs[:,:,0]
    d,ix = np.where(nh[:,START]>4)
    t = START[ix]
    after = nh[d[:,None],t[:,None]+np.arange(1,5)]<=4
    positive = after.any(1)
    first = np.where(positive,t+1+after.argmax(1),-1)
    meta = pd.DataFrame(dict(day=days[d],step=t,period=np.where(d<16,'early','late'),
                             recovered=positive.astype(int),first=first))
    return obs[d,t],meta


def score(rows,pred):
    losses = (pred-rows.recovered.to_numpy())**2
    return pd.Series(losses,index=rows.day).groupby(level=0).mean().mean()


def run():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    OUT.mkdir(exist_ok=True,parents=True)
    x,frame = samples()
    train = frame.period.to_numpy()=='early'
    labels = frame.recovered.to_numpy()
    frame.to_csv(OUT/'windows.csv',index=False)
    coverage = []
    for name in ['early','late']:
        f = frame[frame.period==name]
        coverage.append([name,f.day.nunique(),len(f),f.recovered.sum(),len(f[f.recovered==1].drop_duplicates(['day','first']))])
    support=pd.DataFrame(coverage,columns='period days windows positive distinct_returns'.split())
    support.to_csv(HERE/'support.csv',index=False)
    print(support.to_string(index=False),flush=True)
    if any(len(np.unique(labels[mask]))!=2 for mask in [train,~train]):
        print('Indeterminate: a period lacks both outcome classes.')
        return
    warnings.simplefilter('error',ConvergenceWarning)
    common = Features(0).get(x,'raw')
    evaluated = frame.loc[~train].copy()
    scores = []
    models = {}
    def fit(name,features):
        est = make_pipeline(StandardScaler(),LogisticRegression(C=1,solver='lbfgs',max_iter=2000,tol=1e-7))
        est.fit(features[train],labels[train])
        models[name] = est
        return est.predict_proba(features[~train])[:,1]

    predictions = {'frequency':np.full((~train).sum(),labels[train].mean()),
                   'trend':fit('trend',x[:,[0,11,12]]),'raw':fit('raw',common)}
    for seed in range(8):
        feature = Features(seed)
        np.testing.assert_array_equal(common,feature.get(x,'raw'))
        for arm in ['fixed','learned']:
            key = f'{arm}_{seed}'
            predictions[key] = fit(key,feature.get(x,arm))
        methods = ['frequency','trend','raw',f'fixed_{seed}',f'learned_{seed}']
        b = [score(evaluated,predictions[k]) for k in methods]
        scores.append([seed,*b,b[-1]<min(b[1:-1])])
    joblib.dump(models,OUT/'models.joblib')
    evaluated.assign(**predictions).to_csv(OUT/'predictions.csv',index=False)
    result = pd.DataFrame(scores,columns='seed frequency trend raw fixed learned passes'.split())
    result.to_csv(HERE/'scores.csv',index=False)
    print(result.round(5).to_string(index=False))

if __name__=='__main__':
    run()
