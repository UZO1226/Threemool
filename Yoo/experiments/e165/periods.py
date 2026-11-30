"""Post-review period diagnostics on immutable e165 outputs."""
from pathlib import Path
import pandas as pd
from scipy.stats import spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

root=Path('/home/jio/fcsrl_src/results/e165/main')
d=pd.read_csv(root/'windows.csv',parse_dates=['time']).set_index('time')
d['matured']=d.target.reindex(d.index-pd.Timedelta(hours=1)).to_numpy()
rows=[]
for lo,hi in [(0,19),(20,39),(40,79)]:
    p=d[d.day.between(lo,hi)]
    v=p.dropna(subset=['matured'])
    row=dict(day_start=lo, day_end=hi, n=len(p), residual_mean=p.target.mean(),residual_sd=p.target.std(),
             spread_absolute=spearmanr(p.spread,abs(p.target)).statistic,
             matured_count=len(v),matured_rho=spearmanr(v.matured,v.target).statistic)
    for k in ['spread','nh4','d15','mean']:
        row['rho_'+k]=spearmanr(p[k],p.target).statistic
    rows.append(row)
table=pd.DataFrame(rows)
table.to_csv(root/'periods.csv',index=False)
print(table.round(3).to_string(index=False))
p=d[d.day>=40]
cols=['nh4','d15','spread','log_odds','mean','d60','no3','do1','do2','do3','inflow','temp','air','air_change','sin','cos']
in_sample=make_pipeline(StandardScaler(),Ridge(alpha=1)).fit(p[cols],p.target).predict(p[cols])
print('Descriptive in-sample rho only:',spearmanr(p.target,in_sample).statistic)
