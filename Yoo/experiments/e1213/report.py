"""Score the two prespecified tests at the seed and model level."""
import runpy
import numpy as np
import pandas as pd
from history_probe import ARMS,HERE,OUT,TABLES,WORLDS,allowed_days

METRICS = ("base_mae","level_mae","history_mae","matched_level_move","matched_history_move")


def main():
    days = allowed_days()
    daily = np.empty((2,8,3,33,len(METRICS)))
    for w,world in enumerate(WORLDS):
        for s in range(8):
            with np.load(OUT/f"{world}_{s}.npz") as z:
                a,l,h,b,ml,mh = z["commands"].transpose(1,0,2,3)
            v = np.stack([abs(a-b),abs(l-b),abs(h-b),abs(ml-a),abs(mh-a)],axis=-1)
            daily[w,s] = v.reshape(3,33,5,95,5).mean((2,3))
    means = daily.mean(3)
    levels = pd.DataFrame(means.mean(1).reshape(-1,5),index=pd.MultiIndex.from_product([WORLDS,ARMS],names=["world","arm"]),columns=METRICS)
    levels.to_csv(TABLES/"levels.csv")
    rows = []
    for s in range(8):
        for i,arm in enumerate(ARMS):
            b,l,h,ml,mh = means[:,s,i].T
            checks = (b>0).all(),(l<=b/2).all(),(l<h).all()
            rows.append([arm,s,*checks,all(checks),(ml>mh).all()])
    gates = pd.DataFrame(rows,columns="arm seed positive halved better primary matched".split())
    gates.to_csv(TABLES/"seeds.csv",index=False)
    gaps = np.stack([daily[...,1]-daily[...,2],daily[...,3]-daily[...,4]],axis=-1)
    weights = runpy.run_path(str(HERE.parent/"e1121/report.py"))["weights"](np.array(days))
    seeds = np.vstack([np.arange(8),np.random.default_rng(198).integers(8,size=(399,8))])
    draws = np.stack([np.einsum("wsadk,d->wak",gaps[:,ss],ww)/8 for ss,ww in zip(seeds,weights)])
    rows = []
    for w,world in enumerate(WORLDS):
        for i,arm in enumerate(ARMS):
            for k,metric in enumerate(("level_minus_history_mae","matched_move_difference")):
                d = draws[:,w,i,k]
                rows.append([world,arm,metric,d[0],*np.quantile(d[1:],[.025,.975])])
    pd.DataFrame(rows,columns="world arm contrast delta lo hi".split()).to_csv(TABLES/"contrasts.csv",index=False)
    print(levels.round(2).to_string())
    print(gates.groupby("arm")[["positive","halved","better","primary","matched"]].sum())


if __name__=="__main__":
    main()
