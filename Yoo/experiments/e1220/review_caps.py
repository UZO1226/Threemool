"""Recalculate time near the model caps and factual-replay and policy thresholds."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=Path('/home/jio/fcsrl_src/results')

def main():
    rows,curves=[],[]
    for world in ['v11','past148']:
        with np.load(ROOT/f'e1210/{world}_0.npz') as z:
            arrays={'record':z['values'][6,...,:3],'prior':z['values'][0,...,:3]}
        for group,offset in [('even',0),('odd',1)]:
            for arm,idx in [('full',2),('frozen',5)]:
                with np.load(ROOT/f'e1218/{world}_{group}_{arm}.npz') as z:
                    arrays[group+'_'+arm]=z['values']
                member=[]
                for s in range(offset,8,2):
                    with np.load(ROOT/f'e1210/{world}_{s}.npz') as z:
                        member.append(z['values'][idx,...,:3])
                arrays[group+'_'+arm+'_members']=np.stack(member)
            x,y=[arrays[group+'_'+a][...,1].ravel() for a in ['full','frozen']]
            grid=np.unique(np.r_[x[x>=4],y[y>=4]])
            delta=(np.searchsorted(np.sort(y),grid,'right')-np.searchsorted(np.sort(x),grid,'right'))*1425/x.size
            curves.append([world,group,len(grid),(delta>0).mean(),delta.min(),delta.max()])
        for arm,v in arrays.items():
            x,d=v[...,1],v[...,2]
            vals=[1425*(x>t).mean() for t in (4,6,8,10)]
            rows.append([world,arm,*vals,1425*(x>=10.97135-1e-4).mean(),1425*(d>=6.60955-1e-4).mean()])
    frame=pd.DataFrame(rows,columns='world arm above4 above6 above8 above10 nh4_cap do_max_cap'.split())
    frame.to_csv(HERE/'review_caps.csv',index=False)
    c=pd.DataFrame(curves,columns='world group levels fraction_positive min_delta max_delta'.split())
    c.to_csv(HERE/'review_curve_comparison.csv',index=False)
    print(frame.round(1).to_string(index=False));print(c.round(4).to_string(index=False))

if __name__=='__main__':
    main()
