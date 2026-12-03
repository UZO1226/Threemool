"""Score fixed residual gains against recorded-air replay and native checkpoints."""
from itertools import product
import runpy
import numpy as np
import pandas as pd
from residual import HERE,OUT,TABLES,WORLDS,NAMES,allowed_days

weights=runpy.run_path(str(HERE.parent/"e1121/report.py"))["weights"]
PAIRS=[(i,6) for i in range(6)]+[(1,2),(4,5),(1,0),(4,3),(1,4)]


def main():
    days=allowed_days()
    daily=np.empty((2,8,7,len(days),3))
    for w,s in product(range(2),range(8)):
        with np.load(OUT/f"{WORLDS[w]}_{s}.npz") as z:
            np.testing.assert_equal(z["days"],days)
            np.testing.assert_equal(z["arms"],NAMES)
            air,nh,do=z["values"][...,:3].transpose(3,0,1,2)
        ep=np.stack([air.sum(-1)*.25,(nh>4).sum(-1)*15,(do>2).sum(-1)*15],axis=-1)
        daily[w,s]=ep.reshape(7,len(days),5,3).mean(2)
    np.savez_compressed(OUT/"daily.npz",daily=daily,days=days)
    TABLES.mkdir(exist_ok=True,parents=True)
    mean=daily.mean(3)
    levels=pd.DataFrame(mean.mean(1).reshape(-1,3),index=pd.MultiIndex.from_product([WORLDS,NAMES],names=["world","arm"]),columns=["air_m3","nh4_min","do_min"])
    levels.to_csv(TABLES/"levels.csv")
    seeds=np.vstack([np.arange(8),np.random.default_rng(198).integers(8,size=(399,8))])
    draws=np.stack([np.einsum("wsadk,d->wak",daily[:,ss],ww)/8 for ss,ww in zip(seeds,weights(np.array(days)))])
    comparisons=[]
    gates=[]
    for a,b in PAIRS:
        x,y=mean[:,:,a],mean[:,:,b]
        by_metric=(x<=y*np.array([.99,1,1])).all(0)
        for seed,checks in enumerate(by_metric):
            gates.append([NAMES[a],NAMES[b],seed,*checks,checks.all()])
        diff=draws[:,:,a]-draws[:,:,b]
        for w,k in product(range(2),range(3)):
            lo,hi=np.quantile(diff[1:,w,k],[.025,.975])
            comparisons.append([NAMES[a],NAMES[b],WORLDS[w],levels.columns[k],diff[0,w,k],lo,hi])
    gs=pd.DataFrame(gates,columns="arm ref seed saves nh4 do joint".split())
    gs.to_csv(TABLES/"seeds.csv",index=False)
    pd.DataFrame(comparisons,columns="arm ref world metric delta lo hi".split()).to_csv(TABLES/"contrasts.csv",index=False)
    print(levels.round(2))
    print(gs.groupby(["arm","ref"])[["saves","nh4","do","joint"]].sum())
    print("primary gate",gs.query("arm == 'full_half' and ref == 'record'").joint.sum()>=7)


if __name__=="__main__":
    main()
