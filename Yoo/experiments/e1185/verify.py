"""Independently reproduce one trajectory per condition and recompute paired intervals."""
import joblib
import numpy as np
import pandas as pd
from morning import ROOT, OUT, TABLES, previous

train,days,frame=previous.load()
with np.load(OUT/"morning.npz") as z:
    path,truth=z["paths"],z["truth"]
    np.testing.assert_array_equal(days,z["days"])
tree=previous.dw.GBMDynamics(ROOT/"e1184/tree.pkl")
xm,xs,spl,coef=joblib.load(ROOT/"e1184/spline.pkl")[4]
g=frame.loc[str(days[-1])]
measured=g[previous.dw.STATE].to_numpy()
zone=g[previous.dw.ZONES].to_numpy()
exo=g[previous.dw.EXO].to_numpy()
for f in range(2):
    for a,cols in enumerate([[],[0],[1,2,3,4],[0,1,2,3,4]]):
        current=measured[0].copy()
        for t in range(48):
            if t>0 and t%12==0:
                current[cols]=measured[t,cols]
            x=np.r_[current,exo[t],zone[t]/1000,zone[max(0,t-1)]/1000][None]
            if f==0:
                delta=[mdl.predict(x)[0] for mdl in tree.models[4]]
            else:
                v=(x-xm)/xs
                delta=(coef[0]+v@coef[1:25]+spl.transform(v[:,:14])@coef[25:]).ravel()
            current=np.clip(current+delta,0,tree.hi)
            np.testing.assert_allclose(current,path[f,a,4,-1,t],atol=1e-8,rtol=0)
w=previous.blocks.weights(days)
tab=pd.read_csv(TABLES/"summary.csv")
for row in tab.itertuples():
    f=["tree","spline"].index(row.family)
    def metric(arm):
        a=["none","nh4","other","all"].index(arm)
        err=np.abs(np.mean(path[f,a,...,0],axis=0)-truth[:,:,0])
        return err.mean(1) if row.time=="all48" else err[:,int(row.time[:-1])*4-1]
    labels=row.condition.split("_minus_")
    daily=metric(labels[0])
    if len(labels)==2:
        daily-=metric(labels[1])
    draws=np.sum(w[1:]*daily[None],axis=1)
    np.testing.assert_allclose([row.point,row.lo,row.hi],[daily.mean(),*np.percentile(draws,[2.5,97.5])],atol=1e-10)
print("8 scalar paths (48 steps x 5 states), 60 summary rows, all paired intervals verified.")
