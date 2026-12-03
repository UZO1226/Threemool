"""Audit peer claims using forecast arrays before averaging over dates."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
with np.load('/home/jio/fcsrl_src/results/e1227/sensors.npz') as raw:
    held, trend, model, truth = raw['estimates']
    spread = raw['delta'].std(axis=0)
    dates = raw['days']
rows = []
for period,ix in [('early',slice(16)),('late',slice(16,None))]:
    observed = (truth-held)[ix]
    scores = {}
    for method,prediction in [('held',held),('trend',trend),('model',model)]:
        error = (prediction-truth)[ix]
        change = (prediction-held)[ix]
        bias = error.mean()
        corr = np.corrcoef(change.ravel(),observed.ravel())[0,1] if change.std()>0 else np.nan
        scores[method] = np.abs(error).mean(axis=1)
        rows.append([period,method,bias,np.abs(error-bias).mean(),corr,np.abs(observed).mean(),
                     change.mean(),observed.mean(),spread[ix].mean()])
    for a,b in [('model','held'),('model','trend'),('trend','held')]:
        print(period,a,b,int((scores[a]<scores[b]).sum()),'/',len(dates[ix]))
summary = pd.DataFrame(rows,columns='period method bias centered_mae change_correlation observed_mae mean_change observed_change member_sd'.split())
summary.to_csv(HERE/'review_errors.csv',index=False)
print(summary.round(5).to_string(index=False))
print('pooled model bias',np.mean(model-truth))
