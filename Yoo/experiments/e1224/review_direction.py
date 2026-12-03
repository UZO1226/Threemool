"""Recompute direction, magnitude, extreme exposure, and rank from replay paths."""
import numpy as np
import pandas as pd
from contrast import OUT,TABLES,old

_, records=old.load_development(None)
rows=[]
for name in old.WORLDS:
    with np.load(OUT/f'{name}.npz') as z:
        state=np.stack([records[d]['state'][1:] for d in z['days']])
        x=z['paths']
        for k,(metric,cut) in enumerate([('nh4',4),('do',2)]):
            measured=state[:,:,0] if k==0 else state[:,:,2:].max(2)
            obs=np.diff((15*(measured>cut).sum(1)).reshape(-1,2),axis=1).ravel()
            for i,mode in enumerate(['own','swapped']):
                daily=15*(x[i,:,:,:,k+1]>cut).sum(2).mean(1)
                pred=np.diff(daily.reshape(-1,2),axis=1).ravel()
                mask=obs!=0
                rho=pd.Series(obs).rank().corr(pd.Series(pred).rank())
                rows.append([name,metric,mode,mask.sum(),sum(np.sign(pred[mask])==np.sign(obs[mask])),rho,
                             abs(obs).mean(),abs(pred).mean(),(daily>1200).sum(),(daily==1425).sum(),
                             abs(.5*pred-obs).mean()])
out=pd.DataFrame(rows,columns=['world','metric','schedule','nonzero','correct','rho','observed_size','predicted_size','over1200','all95','half_mae'])
out.to_csv(TABLES/'review_direction.csv',index=False)
print(out.to_string(index=False))
