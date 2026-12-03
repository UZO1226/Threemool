"""Exploratory checks of the previously unregistered deeper air savings."""
import numpy as np
import pandas as pd
from matched import load_period,date_means,PERIODS,FITS,RAW,HERE,QS,ARMS,stats
rng=np.random.default_rng(1121)
periods=[]
for period in PERIODS:
    days,panel=load_period(period)
    print(period,'neutral NH4 exceedance minutes',panel[0,:,2].mean())
    acts=[]
    for fit in FITS:
        with np.load(RAW/f'{period}_{fit}.npz') as z:
            acts.append(z['actions'][0].sum(-1).mean())
    print('q20 L cuts per day',acts[0],np.mean(acts))
    periods.append(date_means(days,panel,rng))
rows=[]
for period,raw in zip(('equal_periods',*PERIODS),[np.mean(periods,axis=0),*periods]):
    changes=raw-raw[:,:1]
    changes[:,:,0]*=-100/raw[:,0:1,0]
    at={}
    for i,arm in enumerate(ARMS):
        curve=changes[:,1+5*i:6+5*i]
        for b in (2.,2.5):
            at[arm,b]=stats.crossing(curve,b)[:,1]
        # First mean NH4 increase of 0.05; if a curve never crosses it, leave unestimated.
        swapped=curve[:,:,[1,0,2,3]]
        at[arm,'cap']=stats.crossing(swapped,.05)[:,1]
    for b in (2.,2.5):
        for a in ('F','H','L'):
            rows.append([period,'mean_NH',str(b),'N-'+a,*stats.summary(at['N',b]-at[a,b])])
    rows.append([period,'savings_pct','first_NH_cap','L-N',*stats.summary(at['L','cap']-at['N','cap'])])
pd.DataFrame(rows,columns=['period','metric','setting','contrast','point','lo','hi','valid']).to_csv(HERE/'review_deep.csv',index=False)
