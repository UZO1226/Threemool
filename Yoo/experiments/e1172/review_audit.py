"""Reconstruct the review's U versus N volume and resolution checks from paths."""
import numpy as np
import pandas as pd
from sensitivity import ROOT, HERE, stats

raw = []
for fit in range(113101,113109):
    with np.load(ROOT/f"e1131/dev_{fit}.npz") as n, np.load(ROOT/f"e1132/fit_{fit}.npz") as u:
        t = n["trace"]
        x = np.concatenate([t[[0]], t[n["arm"]=="N"], u["u"]])
        x = x.astype(float).reshape(13,27,5,95,3).mean(2)
        raw.append(np.concatenate([x[:,:,:,0]*.00025, x[:,:,:,1].mean(2)[:,:,None]],axis=-1))
        days = n["day"]
        np.testing.assert_array_equal(days,u["dev_raw_days"])
panel = np.mean(raw,axis=0)
draws = []
volumes = []
for w in stats.weights(days):
    air = panel[:,:,:95].sum(2) @ w
    saved = 100*(1-air/air[0])
    selected = []
    for ids in ([0,*range(1,6)], [0,*range(6,13)]):
        curve = saved[ids]
        hi = np.flatnonzero(curve>=1)[0]
        p = (1-curve[hi-1])/(curve[hi]-curve[hi-1])
        selected.append((1-p)*panel[ids[hi-1]]+p*panel[ids[hi]])
    n,u = selected
    nh_n,nh_u = (w@(z[:,-1]-panel[0,:,-1]) for z in (n,u))
    v = air[0]*.01
    gap = nh_u-nh_n
    row = []
    for count in (1,2,4,8,95):
        blocks = np.stack([np.sum((u-n)[:,i],axis=1) for i in np.array_split(np.arange(95),count)],axis=1)
        exp = np.abs(w[:,None]*blocks).sum()
        clock = np.abs(w@blocks).sum()
        if count==4:
            volumes.append((v,exp,nh_u,nh_n,gap,nh_u/v))
        row.append((gap/exp, gap/clock if clock>1e-10 else np.inf))
    draws.append(row)
draws=np.array(draws)
rows=[]
for j,k in enumerate((1,2,4,8,95)):
    for i,name in enumerate(("day_clock","clock")):
        if k==1 and i==1:continue
        rows.append([k,name,*stats.summary(draws[:,j,i])])
pd.DataFrame(rows,columns=["bins","scope","point","lo","hi","draws"]).to_csv(HERE/"review_bins.csv",index=False)
v,e,eu,en,g,k=np.array(volumes).T
print("V E effect_U effect_N gap K:",np.array(volumes)[0])
print("399 draws with E<V, N<0, U<0:",*(int(np.sum(x[1:])) for x in (e<v,en<0,eu<0)))
print("399 draws with worst >=0:",int(np.sum((g-k*e)[1:]>=0)))
np.testing.assert_allclose(g-k*e,(1-e/v)*eu-en,atol=1e-12)
with np.load(ROOT/"e1172/budget_1.npz") as z:
    np.testing.assert_allclose(z["score"][:,0,:2],np.column_stack([g,k]),atol=1e-9)
    np.testing.assert_allclose(z["score"][:,0,5],draws[:,2,0],atol=1e-9)
