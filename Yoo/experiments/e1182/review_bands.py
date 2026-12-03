"""Audit post hoc duration definitions on the registered, holdout-excluded donors."""
import json
import numpy as np
from support import HERE, ROOT, TIMES, read

days, raw = read()
flow = raw[:63,:,-1]
bounds = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
holdout = {d for i,d in enumerate(bounds["train"]) if i//7 in (3,7,11,15,19,23)}
with np.load(ROOT/"e1176/actions.npz") as z:
    print("calendar overlaps", [len(holdout & set(p)) for p in np.split(z["day"],[81,108])],
          [len(holdout & set(bounds[key])) for key in ("val","test")])
with np.load(ROOT/"e1182/support.npz") as z:
    order = z["order"][:,:,:10]
    ratio = flow[:,TIMES[:,None]+np.arange(4)]/flow[:,TIMES-1,None]
    np.testing.assert_array_equal(ratio,z["ratio"][...,:4])
    mean = ratio.mean(-1)
    hold = ((ratio>=.96)&(ratio<=1.04)).all(-1)
    for name,cut in [("registered",((ratio>=.86)&(ratio<=.94)).all(-1)),("all_le94",(ratio<=.94).all(-1)),
                     ("all_80_94",((ratio>=.80)&(ratio<=.94)).all(-1)),("mean_86_94",(mean>=.86)&(mean<=.94)),
                     ("mean_le94",mean<=.94)]:
        for hname,h in [("unchanged_hold",hold),("mean_hold",(mean>=.96)&(mean<=1.04))]:
            match = (cut[order,np.arange(6)[None,:,None]].sum(-1)>=2)&(h[order,np.arange(6)[None,:,None]].sum(-1)>=2)
            print(name,hname,cut.sum(),cut.sum(0).tolist(),match[:21].sum(),match[21:].sum())
    print("reference scheduled: first sd & mean quantiles",ratio[...,0].std(), np.percentile(mean,[5,95]))
# Compare only the original registered 63 days, excluding e68.
starts = np.arange(1,92)
x = flow[:,starts[:,None]+np.arange(4)]/flow[:,starts-1,None]
print("all starts matching 91/day convention",x.shape[:2],
      ((x>=.86)&(x<=.94)).all(-1).sum(),(x<=.94).all(-1).sum(),
      ((x.mean(-1)>=.86)&(x.mean(-1)<=.94)).sum())
