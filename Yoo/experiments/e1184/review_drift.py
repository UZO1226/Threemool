"""Check accumulated error through noon and decompose existing afternoon paths."""
import numpy as np
from replay import ROOT

with np.load(ROOT/"e1184/replay.npz") as z:
    truth=z["state"][:,:,0]
    path=z["forecast"][:,:,:,:,0]
    step=z["one"]
    days=z["days"]
error=path-truth[None,None,:,1:]
print("observed NH4 at start/12/24/36/48",truth[:,[0,12,24,36,48]].mean(0))
for k,arm in enumerate(("tree","spline")):
    direct=step[k]-np.diff(truth[:,48:],axis=1)
    feedback=np.diff(path[k,:,:,47:],axis=2)-step[k]
    increase=error[k,:,:,48:]-error[k,:,:,47,None]
    np.testing.assert_allclose(np.cumsum(direct+feedback,axis=2),increase,atol=1e-12)
    print(arm,"morning error",error[k].mean((0,1))[[11,23,35,47]],"afternoon increase/direct/feedback",
          increase.mean(),direct.cumsum(2).mean(),feedback.cumsum(2).mean(),
          "days signed error >3",(error[k].mean((0,2))>3).sum(),
          "one step mean",direct.mean(),"day bias",error[k].mean())
for fit in range(113101,113109):
    with np.load(ROOT/f"e1171/dev_raw_{fit}.npz") as z:
        idx=np.searchsorted(z["day"],days)
        np.testing.assert_array_equal(z["day"][idx],days)
        vals=z["step"][idx]
        print("archived tree",fit,"same 20 dates measured-input afternoon bias",(vals[...,0]-vals[...,4]).mean())
