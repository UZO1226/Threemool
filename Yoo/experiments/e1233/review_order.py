"""Check both switch orders and intraday air differences in the original trajectories."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
rows=[]
for world,group in product(['v11','past148'],['even','odd']):
    with np.load(Path('/home/jio/fcsrl_src/results/e1233')/f'{world}_{group}.npz') as z:
        assert z['cells'].tolist()==['TT','ST','TS','SS']
        p=z['values'][z['arms'].tolist().index('learned')]
    tt,st,ts,ss=p[:,:,:,0].reshape(4,17,5,95).mean(2)/4
    delta=[(x-y).sum(1) for x,y in [(st,tt),(ss,st),(ts,tt),(ss,ts)]]
    np.testing.assert_allclose(delta[0]+delta[1],delta[2]+delta[3],atol=1e-9)
    blocks=[(ss-tt)[:,a:b].sum(1).mean() for a,b in [(0,32),(32,64),(64,95)]]
    rows.append([world,group,*[x.mean() for x in delta],*[sum(x>0) for x in delta],*blocks,
                 100*delta[0].mean()/tt.sum(1).mean()])
table=pd.DataFrame(rows,columns='world group st_tt ss_st ts_tt ss_ts pos_st_tt pos_ss_st pos_ts_tt pos_ss_ts early middle late st_pct'.split())
table.to_csv(here/'review_order.csv',index=False)
print(table.round(2).to_string(index=False))
