"""Paired score contrasts and calibration checks for the independent review."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, zscore
from forward_report import data, resampled
from forward import HERE, RAW, base

days, panel = data()
rng = np.random.default_rng(1121)
periods = []
correlations = []
for ix in np.array_split(np.arange(54), 2):
    subset = panel[:,:,ix]
    last, _, _, nh, f, h, y = subset
    ranked = rankdata(subset,axis=-1)
    correlations.append([np.mean([np.corrcoef(ranked[a,j],ranked[b,j])[0,1] for j in range(6)])
                         for a,b in ((3,4),(3,5),(4,5))])
    joint = [op(last,axis=-1) + op(nh,axis=-1) for op in (zscore,rankdata)]
    periods.append(resampled(days[ix],np.stack([nh,f,h,*joint,y]),rng))
rows=[]
for name,vals in zip(('equal','first','later'),[np.mean(periods,axis=0),*periods]):
    for key,v in [('H-N',vals[2]-vals[0]),('z-N',vals[3]-vals[0]),('rank-N',vals[4]-vals[0]),('z-F',vals[3]-vals[1])]:
        rows.append([name,key,v[0],*np.percentile(v[1:],[2.5,97.5])])
pd.DataFrame(rows,columns=['period','contrast','point','lo','hi']).to_csv(HERE/'review_components.csv',index=False)
print('rank correlations N/F, N/H, F/H',np.mean(correlations,axis=0))
with np.load(RAW/'inputs.npz') as z:
    states=z['states']
bank=base.REF.bank()
with np.load(base.REF.OUT/'calibration.npz') as ref:
    for arm in ('feasibility','head'):
        sig=base.REF.signals(bank[arm],states).reshape(54,6,32)
        u=np.array([base.REF.percentile(ref[arm][j,k],sig[:,j,k]) for j in range(6) for k in range(32)])
        print(arm,'q10/50/90',np.quantile(u,[.1,.5,.9]),'lower, upper tail',np.mean(u<.1),np.mean(u>.9))
