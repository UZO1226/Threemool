"""Identify which two tested settings give the full-sample constrained maximum."""
import numpy as np
import pandas as pd
from capacity import TABLES, ARMS, QS, collect, stats

def main():
    _,panel=collect()
    mean=panel.mean(axis=1)
    change=mean-mean[0]
    change[:,0]*=-100/mean[0,0]
    caps=pd.read_csv(TABLES/'capacity.csv',dtype={'block':str}).set_index(['block','arm'])
    rows=[]
    for i,arm in enumerate(ARMS):
        curve=np.concatenate([np.zeros((1,4)),change[1+5*i:6+5*i]])
        best=float(caps.loc[('all',arm),'point'])
        for j,(a,b) in enumerate(zip(curve,curve[1:])):
            if b[0]==a[0]:
                continue
            f=(best-a[0])/(b[0]-a[0])
            point=a+f*(b-a)
            if -1e-10<=f<=1+1e-10 and np.all(point[1:]<=stats.LIMIT+1e-10):
                binding=[m for m,val,cap in zip(stats.METRICS[1:],point[1:],stats.LIMIT)
                         if abs(val-cap)<1e-9]
                rows.append([arm,0 if j==0 else QS[j-1],QS[j],f,*point,','.join(binding) or 'setting'])
                break
        else:
            raise AssertionError(f'No feasible operating point matches {arm} maximum')
    pd.DataFrame(rows,columns=['arm','from_q','to_q','fraction','savings_pct','nh','nh_minutes','do_minutes','binding']).to_csv(TABLES/'operating_points.csv',index=False)

if __name__=='__main__':
    main()
