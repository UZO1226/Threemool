"""Check discrimination and the zero forecast in the archived day blocks."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
with np.load("/home/jio/fcsrl_src/results/e1174/events.npz") as z:
    p,y,w,days,names=(z[k] for k in ("prob","target","weight","days","names"))
assert p.shape==(4,27,47,2)
def summary(x):
    good=x[1:][np.isfinite(x[1:])]
    return [x[0],*np.quantile(good,[.025,.975]),len(good)]
rows=[]
for j,key in enumerate(("NH4","DO")):
    obs=y[:,:,j]
    for i,name in enumerate(names):
        score=p[i,:,:,j]
        auc=[]
        for weights in w:
            wt=np.repeat(weights,47)
            use=wt>0
            yy=obs.ravel()[use]
            auc.append(roc_auc_score(yy,score.ravel()[use],sample_weight=wt[use]) if np.unique(yy).size==2 else np.nan)
        rows.append([key,name,"auc",*summary(np.array(auc))])
        rows.append([key,name,"brier_minus_zero",*summary(w@(((score-obs)**2)-obs).mean(1))])
    m=p[0,:,:,j]
    print(key,"zero score",obs.mean(),"nonzero",np.count_nonzero(m),"/",m.size,
          "prob + and -",m[obs].mean(),m[~obs].mean(),"minutes on event/no-event days",
          m[obs.any(1)].sum(1).mean()*15,m[~obs.any(1)].sum(1).mean()*15)
obs=15*y[:,:,0].sum(1)
daily=pd.DataFrame({"day":days,"observed":obs,**{name:15*p[i,:,:,0].sum(1) for i,name in enumerate(names)}})
print(daily[daily.observed>0].to_string(index=False))
print("R range",daily.R.min(),daily.R.max())
daily[daily.observed>0].to_csv(HERE/"review_days.csv",index=False)
pd.DataFrame(rows,columns=["target","name","metric","point","lo","hi","valid"]).to_csv(HERE/"review_auc.csv",index=False)
