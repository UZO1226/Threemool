"""Recalculate unrestricted matching for each period and expose physical differences."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog

def main():
    here=Path(__file__).resolve().parent
    rows, members = [], []
    for arm in ['full','frozen']:
        for group in ['even','odd']:
            with np.load(f'/home/jio/fcsrl_src/results/e1219/{group}_{arm}.npz') as z:
                v,e,seeds=z['members'],z['ensemble'],z['seeds']
            for period,ix in [('early',slice(0,16)),('late',slice(16,None)),('all',slice(None))]:
                base=e[:,ix].mean(1)
                d=v[:,:,ix].mean(2)-base[:,None,:]
                scale=np.column_stack([base[:,0]/100,np.full((2,2),15)])
                a=(d/scale[:,None,:]).transpose(0,2,1).reshape(6,4)
                # Eliminate the last probability using the simplex constraint.
                diff=a[:,:3]-a[:,3,None]
                mat=np.vstack([np.column_stack([diff,-np.ones(6)]),[1,1,1,0]])
                sol=linprog([0,0,0,1],A_ub=mat,b_ub=np.r_[-a[:,3],1],bounds=[(0,1)]*3+[(None,None)])
                assert sol.success
                p=np.r_[sol.x[:3],1-sum(sol.x[:3])]
                delta=np.einsum('s,wsk->wk',p,d)
                np.testing.assert_allclose((delta/scale).max(),sol.fun)
                for w,name in enumerate(['v11','past148']):
                    rows.append([arm,group,period,name,sol.fun,*delta[w],100*delta[w,0]/base[w,0]])
                    if period=='all':
                        members.extend([[arm,group,name,s,*line] for s,line in zip(seeds,d[w])])
    out=pd.DataFrame(rows,columns='arm group period world gap air nh4 do air_pct'.split())
    out.to_csv(here/'review_periods.csv',index=False)
    ind=pd.DataFrame(members,columns='arm group world seed air nh4 do'.split())
    ind.to_csv(here/'review_individuals.csv',index=False)
    print(out.round(3).to_string(index=False))
    print(ind.query("arm=='full'").round(1).to_string(index=False))
if __name__=='__main__':
    main()
