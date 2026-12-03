"""Check absolute airflow levels on factual and simulated neutral states."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
root=Path("/home/jio/fcsrl_src/results")
spec=importlib.util.spec_from_file_location("calendar_stats",here.parent/"e1121/report.py")
stats=importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)
with np.load(root/"e1176/actions.npz") as z:
    a,days,t=z["actions"],z["day"],z["times"]
total=a.sum(-1)
rows=[]
for label,idx in (("initial",slice(0,81)),("middle",slice(81,108)),("late",slice(108,None))):
    weights=stats.weights(days[idx])
    logged=total[0,idx]
    for i,name in enumerate(("logged","neutral","cut")):
        command=total[i,idx]
        gap=command-logged
        estimate=stats.summary(weights@gap.mean(1))
        rows.append([label,name,command.mean(),100*gap.mean()/logged.mean(),
                     abs(a[i,idx]-a[0,idx]).sum(-1).mean(),*estimate])
frame=pd.DataFrame(rows,columns=["period","arm","flow","signed_pct","distance_to_current","signed","lo","hi","draws"])
frame.to_csv(here/"review_levels.csv",index=False)
print(frame.to_string(index=False))
with np.load(root/"e1122/dev_raw_0.npz") as z:
    np.testing.assert_array_equal(days[108:],z["day"])
    factual=z["state"][:,t,0].mean(0)
    measured=z["zone"][:,:95].sum((1,2)).mean()*.25
traces=[]
for fit in range(113101,113109):
    with np.load(root/f"e1131/dev_{fit}.npz") as z:
        np.testing.assert_array_equal(days[108:],z["day"])
        traces.append(z["trace"][z["arm"]=="B"][0].reshape(27,5,95,3))
path=np.stack(traces).mean((0,2))
air=path[:,:,0]
print("neutral six-step avg flow",air[:,t].mean(),"volumes neutral, logged, relative pct",
      air.sum(1).mean()*.25,measured,100*(air.sum(1).mean()*.25/measured-1))
print("pre-command NH4 min/max across stage means; simulation, observed",
      np.percentile(path[:,t-1,1].mean(0),[0,100]),np.percentile(factual,[0,100]))
print("post-command NH4 simulation min/max",np.percentile(path[:,t,1].mean(0),[0,100]))
