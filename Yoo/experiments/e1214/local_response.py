"""Describe the action change on each visited state, relative to its native proposal."""
import numpy as np
import pandas as pd
from anchored import ARMS,OUT,TABLES,WORLDS,allowed_days,old

def main():
    days = allowed_days()
    _,records = old.load_development(None)
    initial = np.repeat([records[d]['state'][0,0] for d in days],5)
    rows = []
    for world in WORLDS:
        for seed in range(8):
            with np.load(OUT/f'{world}_{seed}.npz') as z:
                values = z['values']
            for arm,v in zip(ARMS,values):
                before = np.column_stack([initial,v[:,:-1,1]])
                diff = before-initial[:,None]
                native = 4500*(1+(v[...,3]+v[...,4]).clip(-1,1))
                change = v[...,0]-native
                for region,mask in [('above',diff>1),('below',diff < -1),('near',abs(diff)<=1)]:
                    rows.append([world,arm,seed,region,int(mask.sum()),change[mask].sum()])
    data = pd.DataFrame(rows,columns='world arm seed region count total_delta'.split())
    by = data.groupby(['world','arm','region'])[['count','total_delta']].sum()
    by['fraction'] = by['count']/by.groupby(level=[0,1])['count'].transform('sum')
    by['mean_delta_m3h'] = by.total_delta/by['count']
    by.drop(columns='total_delta').to_csv(TABLES/'local_response.csv')
    print(by[['fraction','mean_delta_m3h']].round(2))

if __name__=='__main__':
    main()
