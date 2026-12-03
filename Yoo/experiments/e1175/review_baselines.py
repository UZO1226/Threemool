"""Reconstruct the reviewer controls without running a process model."""
from pathlib import Path
import numpy as np
import pandas as pd

root=Path("/home/jio/fcsrl_src/results")
here=Path(__file__).resolve().parent
with np.load(root/"e1122/dev_raw_0.npz") as a,np.load(root/"e1175/scores.npz") as z:
    days,y,w,p=(z[k] for k in ("day","target","weights","prob"))
    np.testing.assert_array_equal(days,a["day"])
    zone=a["zone"]
    state=a["state"]
    np.testing.assert_array_equal(y,state[:,49:,2:].max(-1)>2)
    signals=dict(RR=p[0],air=zone[:,48:95].sum(-1),prior_DO=state[:,48:95,2:].max(-1),
                 clock=np.broadcast_to(np.arange(47),y.shape))
ok=y.any(1)&(~y).any(1)
weight=w[:,ok]
assert (weight.sum(1)>0).all()
weight=weight/weight.sum(1,keepdims=True)
daily={}
for k,signal in signals.items():
    values=[]
    for s,t in zip(signal[ok],y[ok]):
        gap=s[t,None]-s[~t][None,:]
        values.append((gap>0).mean()+.5*(gap==0).mean())
    daily[k]=np.array(values)
daily["RR_minus_air"]=daily["RR"]-daily["air"]
df=pd.DataFrame(dict(day=days[ok],positive=y[ok].sum(1),**daily))
df.to_csv(here/"review_days.csv",index=False)
for k,v in daily.items():
    draws=weight@v
    print(k,draws[0],*np.quantile(draws[1:],[.025,.975]))
