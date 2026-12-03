"""Verify concentrations before each command and marginal changes by switch order."""
from itertools import permutations
from pathlib import Path
import numpy as np
import pandas as pd
from inputs import ROOT, HERE, TIMES, base

r_states=[]
b_states=[]
orders=[]
parts=[]
for fit in range(113101,113109):
    with np.load(ROOT/f"e1170/dev_raw_{fit}.npz") as z:
        days=z["day"]
        measured=z["truth"][:,TIMES,:]
        recorded=z["morning"][:,:,np.array(TIMES)-1,:]
    env,floor,controller=base.setup()
    env.dyn,digest=base.previous.dynamics(env,fit)
    env.reset([(d,m) for d in days for m in range(5)])
    raw=[]
    for t in range(max(TIMES)+1):
        if t in TIMES:
            raw.append(env.state.copy())
        base.advance(env,controller,1.,floor)
    b_states.append(np.stack(raw,axis=1).reshape(27,5,6,5))
    r_states.append(recorded)
    with np.load(ROOT/f"e1177/fit_{fit}.npz") as z:
        np.testing.assert_array_equal(z["day"],days)
        outputs=z["flow"][0]
        parts.append(z["parts"][0])
        contributions=[]
        for order in permutations(range(3)):
            mask=0
            result=np.zeros(3)
            for j in order:
                new=mask|(1<<j)
                result[j]=(outputs[new]-outputs[mask]).mean()
                mask=new
            contributions.append(result)
        orders.append(contributions)
level=np.stack([measured.mean(0),np.mean(r_states,axis=(0,1,2)),np.mean(b_states,axis=(0,1,2))])
rows=[]
for name,values in zip(("observed","logged_replay","neutral_replay"),level):
    for t,v in zip(TIMES,values):
        rows.append([name,t,*v])
pd.DataFrame(rows,columns=["path","step","NH4","NO3","DO1","DO2","DO3"]).to_csv(HERE/"review_levels.csv",index=False)
o=np.mean(orders,axis=0)
pd.DataFrame(o,columns=["NH4","NO3","DO"],index=["".join(map(str,p)) for p in permutations(range(3))]).to_csv(HERE/"review_orders.csv",index_label="order")
print("Observed, recorded, neutral mean states",level.mean(1))
print("Orders 012,021,102,120,201,210",o)
print("Stage contributions",np.mean(parts,axis=(0,2,3)))
with np.load(ROOT/"e1176/actions.npz") as z:
    a=z["actions"][:2,-27:].sum(-1).reshape(2,-1)
    print("corr at 162 dates/times",np.corrcoef(a)[0,1])
