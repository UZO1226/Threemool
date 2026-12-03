"""Rebuild observed labels, inputs, probabilities and date-balanced scores from plant CSV."""
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from recovery import HERE,OUT, Features, allowed_days, old, samples
sys.path.insert(0,str(HERE.parent/'e1203'))
from verify_forecast import observed_rows


def check():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days = allowed_days()
    raw = observed_rows(days)
    x,meta = samples()
    expected = []
    features = []
    norm = json.loads((old.WORLDS['past148']/'normalizer.json').read_text())['mean'][9]
    for d,day in enumerate(days):
        for t in range(4,91):
            nh = raw[d,:,0].astype(np.float32)
            if raw[d,t,0]<=4:
                continue
            first = next((j for j in range(t+1,t+5) if raw[d,j,0]<=4),-1)
            expected.append([day,t,'early' if d<16 else 'late',int(first!=-1),first])
            features.append([*raw[d,t,:9],norm,raw[d,t-1,9]/9000,nh[t]-nh[t-1],nh[t]-nh[t-4]])
    frame = pd.DataFrame(expected,columns='day step period recovered first'.split())
    pd.testing.assert_frame_equal(frame,pd.read_csv(OUT/'windows.csv'))
    pd.testing.assert_frame_equal(meta,frame)
    np.testing.assert_allclose(x,np.asarray(features,dtype=np.float32),rtol=0,atol=1e-6)
    valid=frame.period=='late'
    support=pd.read_csv(HERE/'support.csv').set_index('period')
    for period,group in frame.groupby('period'):
        positives=group[group['first']>0]
        np.testing.assert_array_equal(support.loc[period].values,[group.day.nunique(),len(group),len(positives),len(set(zip(positives.day,positives['first'])))])
    if frame.loc[valid,'recovered'].nunique()<2 or frame.loc[~valid,'recovered'].nunique()<2:
        print('Verified source windows and insufficient support.')
        return
    pred = pd.read_csv(OUT/'predictions.csv')
    pd.testing.assert_frame_equal(frame[valid].reset_index(drop=True),pred[frame.columns])
    models = joblib.load(OUT/'models.joblib')
    labels=frame.recovered.to_numpy()
    table=pd.read_csv(HERE/'scores.csv').set_index('seed')
    for seed in range(8):
        featurizer=Features(seed)
        ns=['frequency','trend','raw',f'fixed_{seed}',f'learned_{seed}']
        losses=[]
        for key,arm in zip(ns,['frequency','trend','raw','fixed','learned']):
            if arm=='frequency':
                p=np.full(valid.sum(),labels[~valid].mean())
            else:
                v = x[:,[0,11,12]] if arm=='trend' else featurizer.get(x,arm)
                scaler,reg=[step[1] for step in models[key].steps]
                np.testing.assert_allclose(scaler.mean_,v[~valid].mean(0,dtype=float),atol=1e-7)
                xt=(v.astype(float)-scaler.mean_)/scaler.scale_
                probs=expit((xt@reg.coef_.T).ravel()+reg.intercept_[0])
                p=probs[valid]
                grad=(xt[~valid].T@(probs[~valid]-labels[~valid])+reg.coef_[0])/(~valid).sum()
                np.testing.assert_allclose(grad,0,atol=1e-5)
            assert np.all((p>=0)&(p<=1))
            np.testing.assert_allclose(p,pred[key],rtol=0,atol=1e-6)
            truth=labels[valid]
            by_day=[np.mean((p[m]-truth[m])**2) for day in pred.day.unique() for m in [pred.day==day]]
            losses.append(np.mean(by_day))
        row=table.loc[seed]
        np.testing.assert_allclose(row.iloc[:5].to_numpy(float),losses,atol=1e-7)
        assert row.passes==(all(losses[-1]<v for v in losses[1:-1]))
    print('Verified original 15-minute plant CSV, all eligible input rows and first returns, fitted scalers, coefficients, test probabilities and eight date-balanced comparisons.')

if __name__=='__main__':
    check()
