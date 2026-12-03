"""Decompose the measured air budget gap for the two possible switch orders."""
from itertools import product
import numpy as np
import pandas as pd
from crossed import HERE,OUT,CELLS,ARMS

def run():
    rows,parts = [],[]
    for w,g in product(('v11','past148'),('even','odd')):
        with np.load(OUT/f'{w}_{g}.npz') as z:
            x = z['values']
        air = x[...,0].sum(3).mean(2)/4
        nh = (x[...,1]>4).sum(3).mean(2)*15
        do = (x[...,2]>2).sum(3).mean(2)*15
        for i,a in enumerate(ARMS):
            for k,cell in enumerate(CELLS):
                rows.append([w,g,a,cell,air[i,k],nh[i,k],do[i,k]])
            tt,st,ts,ss = air[i]
            path_s,path_t = ss-st,ts-tt
            path = (path_s+path_t)/2
            policy = ((st-tt)+(ss-ts))/2
            diff = ss-tt
            np.testing.assert_allclose(diff,path+policy,atol=1e-8)
            air_trace=x[i,...,0]
            maes=[abs(air_trace[j]-air_trace[k]).mean() for j,k in [(1,0),(3,2)]]
            parts.append([w,g,a,diff,path_s,path_t,path,policy,*maes,diff>0 and 2*path>diff])
    pd.DataFrame(rows,columns='world group arm cell air nh4 do'.split()).to_csv(HERE/'levels.csv',index=False)
    out = pd.DataFrame(parts,columns='world group arm total path_student path_teacher path_term policy_term mae_teacher mae_student passes'.split())
    out.to_csv(HERE/'decomposition.csv',index=False)
    print(out.round(2).to_string(index=False))

if __name__=='__main__':
    run()
