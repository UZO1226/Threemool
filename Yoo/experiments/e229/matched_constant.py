"""Replay constant reductions matching each e229 actor's mean requested multiplier."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from residual import ROOT,world,simulate
w=sys.argv[1]
_,dates,env,floor=world(w,exact=True)
eps=[(d,4) for d in dates]
env.reset(eps)
initial=env.state[:,0].copy()
with np.load(ROOT/f'e229/eval/{w}/policies.npz') as z:
    idx=z['member']==4
    assert list(z['day'][idx])==dates
    actions=z['actions'][:,idx]
    h=z['trace'][:,idx]
    names=z['specs']
with np.load(ROOT/f'e229/eval/{w}/controls.npz') as z:
    neutral=z['neutral'][idx]
scales=1+.3*actions.mean(axis=(1,2),dtype=float)
bank=np.ones((len(dates),len(names),8))
bank[:,:,:7]=scales[None,:,None]
fixed=simulate(env,floor,joblib.load(ROOT/'e225/feedback.joblib'),bank)[0].transpose(1,0,2,3)
def slope(h):
    air=100*(1-h[:,:,0].sum(1)/neutral[:,:,0].sum(1)).mean()
    return (h[:,:,1]-neutral[:,:,1]).mean()/air
rows=[]
for name,acts,dyn,fix,scale in zip(names,actions,h,fixed,scales):
    # Seven decisions at t=0,12,...,72; trace index 11 is the twelfth post-step state.
    obs=np.column_stack([initial,dyn[:,11:72:12,1]])
    corr=np.corrcoef(acts.ravel(),obs.ravel())[0,1]
    rows.append((name,scale,corr,slope(dyn),slope(fix),abs(corr)>=.3 and slope(dyn)<=slope(fix)/2))
df=pd.DataFrame(rows,columns=['policy','constant_scale','r_nh4','learned_slope','fixed_slope','both'])
df.to_csv(Path(__file__).parent/f'constant_{w}.csv',index=False)
print(w,df.describe().to_string(), 'both',df.both.sum(),flush=True)
