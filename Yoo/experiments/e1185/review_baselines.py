"""Score fixed noon baselines and the change since the last actual NH4 update."""
import numpy as np
from morning import ROOT,previous

with np.load(ROOT/"e1185/morning.npz") as z, np.load(ROOT/"e1184/replay.npz") as source:
    d=z["days"]
    np.testing.assert_array_equal(d,source["days"])
    last,target=source["state"][:,[36,48],0].T
    np.testing.assert_array_equal(z["truth"][:,[35,47],0].T,[last,target])
    p=z["paths"][:,:,:,:,-1,0].mean(axis=2)
base=np.abs(target-last)
w=previous.blocks.weights(d)
print("zero MAE",np.abs(target).mean(),"persistence MAE",base.mean(),"true change",(target-last).mean())
for f,model in enumerate(("tree","spline")):
    for a,arm in [(1,"nh4"),(3,"all")]:
        pred=p[f,a]
        change=pred-last
        gain=w@(base-np.abs(pred-target))
        print(model,arm,"MAE",np.abs(pred-target).mean(),"persistence minus model",gain[0],
              np.quantile(gain[1:],[.025,.975]),"change",change.mean(),
              "change correlation",np.corrcoef(target-last,change)[0,1])
