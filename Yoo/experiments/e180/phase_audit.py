"""Post-review sensitivity for e179; no threshold or network tuning."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("e179",here.parent/"e179/run.py")
e=importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
out=e.ROOT/"e180/main"
df=pd.read_csv(e.DATA,encoding="latin1")
df.columns=[k.split(" [")[0] for k in df]
df.index=pd.to_datetime(df.pop("Time"),format="%d-%m-%Y %H:%M:%S")
parts=[]
sens=[]
for start,stop in [("2018-04-01","2018-12-01"),("2018-12-01","2019-02-01"),("2019-02-01","2019-06-01")]:
    group=[]
    for r in range(1,7):
        f=df.loc[(df.index>=start)&(df.index<stop)].copy()
        original=e.windows(f,r)
        times=pd.DatetimeIndex(original["time"][original["normal"]])
        flow=f[f"inflow_SB{r}"]
        level=f[f"level_SB{r}"]
        pos=np.arange(len(f))
        elapsed=pos-np.maximum.accumulate(np.where(flow.to_numpy()>5,pos,-999))
        phase=pd.DataFrame(dict(elapsed=np.minimum(elapsed,72),level=level,
                                delta=level.diff(),flow=flow,last_flow=flow.shift()),index=f.index)
        phase=phase.loc[times].copy()
        phase["target"]=original["target"][original["normal"]]
        group.append(phase)
        if start=="2019-02-01":
            c=f"NH4_SB{r}"
            f.loc[f[c].between(-.1,0),c]=0.
            adjusted=e.windows(f,r)
            sens.append(dict(reactor=r,original=len(times),adjusted=int(adjusted["normal"].sum()),
                             pos=phase.target.sum(),adjusted_pos=int((adjusted["normal"]&adjusted["target"]).sum())))
    parts.append(pd.concat(group,ignore_index=True))
train,cal,ev=parts
with threadpool_limits(limits=2):
    clf=HistGradientBoostingClassifier(random_state=0).fit(train.drop(columns="target"),train.target)
    c,z=[clf.predict_proba(f.drop(columns="target"))[:,1] for f in (cal,ev)]
pred=e.pilot.cutoff(c,cal.target.to_numpy())
rank=e.pilot.cutoff(z,ev.target.to_numpy())
pd.DataFrame(sens).to_csv(out/"sensitivity.csv",index=False)
print(pd.DataFrame(sens).to_string(index=False))
for label,th in [("calibration",pred),("matched",rank)]:
    print(label,((z>th)&ev.target).sum(),((z>th)&~ev.target).sum())
print("AUC, AP",roc_auc_score(ev.target,z),average_precision_score(ev.target,z))
