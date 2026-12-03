"""Recheck exploratory limits and omitted date blocks without changing the verdict."""
import numpy as np
import pandas as pd
from verify import maximum,LIMIT
from capacity import HERE,collect,stats

days,panel=collect()
rows=[]
def delta(ix):
    v=np.einsum('bd,adk->bak',stats.weights(days[ix]),panel[:,ix])
    changes=v-v[:,:1]
    changes[:,:,0]*=-100/v[:,0:1,0]
    return changes
def add(name,vals):
    rows.append([name,*stats.summary(vals)])
v=delta(np.arange(81))
curves=[v[:,1+5*j:6+5*j] for j in range(3)]
add('P-N',maximum(curves[1])-maximum(curves[0]))
at=[stats.crossing(curve,2.) for curve in curves]
add('2pct_N-L_NH_minutes',at[0][:,2]-at[2][:,2])
for cap in (.03,.04,.05,.055,.06,.07):
    LIMIT[0]=cap
    add(f'cap_{cap}',maximum(curves[2])-maximum(curves[0]))
LIMIT[0]=.05
for i,omit in enumerate(np.array_split(np.arange(81),3)):
    subset=delta(np.setdiff1d(np.arange(81),omit))
    add(f'without_{i+1}',maximum(subset[:,11:16])-maximum(subset[:,1:6]))
pd.DataFrame(rows,columns=['check','point','lo','hi','valid']).to_csv(HERE/'review_scope.csv',index=False)
