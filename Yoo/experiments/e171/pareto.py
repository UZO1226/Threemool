"""Native-policy joint outcome counts and paired calendar-block sensitivity."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path("/home/jio/fcsrl_src/results")
OUT=ROOT/"e171/main"


def read(panel,method,seed,world):
    with np.load(ROOT/f"{panel}/main/{method}_{seed}_{world}_1000.npz") as t:
        if panel=="e169":
            dates=pd.DatetimeIndex(t["day"][::5])
            air=t["air"].sum(-1)*.25
            cost=(t["v_nh4"]+t["v_do"]).sum(-1)
            values=np.stack([air,cost],axis=-1).reshape(40,5,2).mean(axis=1)
        else:
            dates=pd.DatetimeIndex(t["dates"])
            y=t["nh4"]
            air=t["air"].sum(-1)*.25
            cost=((y>4)|(y.cumsum(axis=-1)>380)).sum(-1)
            values=np.stack([air,cost],axis=-1).reshape(3,33,5,2).mean(axis=(0,2))
    return pd.DataFrame(values,columns=["air","cost"],index=dates)


def dominance(diff):
    lower=(diff<=0).all(-1)&(diff<0).any(-1)
    higher=(diff>=0).all(-1)&(diff>0).any(-1)
    return lower.astype(int)-higher.astype(int)


def main():
    checks=np.array([[0,-1],[1,-2],[0,0],[1,0],[-1,-1],[1,1]])
    np.testing.assert_array_equal(dominance(checks),[1,0,0,-1,1,-1])
    rows,daily=[],[]
    for panel,n,base,worlds in [("e169",5,"ppo",["v11","past148"]),
                                ("e170",10,"ppolag",["e63","prefix148"])]:
        reference=pd.read_csv(ROOT/f"{panel}/main/curves.csv")
        for world in worlds:
            for seed in range(n):
                a,b=(read(panel,m,seed,world) for m in ["fcsrl",base])
                assert a.index.equals(b.index)
                sub=reference.query("seed==@seed and world==@world and scale==1000").set_index("method")
                for frame,method in [(a,"fcsrl"),(b,base)]:
                    np.testing.assert_allclose(frame.mean(0),sub.loc[method,["air","cost"]].to_numpy(float))
                diff=a-b
                day=diff.reindex(pd.date_range("2021-10-01",periods=40)).to_numpy()
                rng=np.random.default_rng(0)
                blocks=((rng.integers(40,size=(2000,8,1))+np.arange(5))%40).reshape(2000,40)
                # Violation counts are discrete. Sum integer counts before dividing so
                # an exact cost tie remains a tie for every bootstrap ordering.
                per_date=5 if panel=="e169" else 15
                cost_counts=np.rint(day[:,1]*per_date)
                np.testing.assert_allclose(day[:,1]*per_date,cost_counts,atol=1e-9,rtol=0,equal_nan=True)
                draws=np.nanmean(day[blocks],axis=1)
                draws[:,1]=np.nanmean(cost_counts[blocks],axis=1)/per_date
                assert np.isfinite(draws).all()
                lo,hi=np.quantile(draws,[.025,.975],axis=0)
                sign=dominance(draws)
                probs=[np.mean(sign==i) for i in [1,-1,0]]
                assert np.isclose(sum(probs),1.)
                avg=diff.mean(0).to_numpy()
                avg[1]=np.nanmean(cost_counts)/per_date
                rows.append(dict(panel=panel,world=world,seed=seed,dates=len(diff),air=avg[0],cost=avg[1],
                                 air_low=lo[0],air_high=hi[0],cost_low=lo[1],cost_high=hi[1],
                                 point=int(dominance(avg)),p_lower=probs[0],p_higher=probs[1],p_tradeoff=probs[2]))
                daily.append(diff.rename_axis("date").reset_index().assign(panel=panel,world=world,seed=seed))
    OUT.mkdir(parents=True,exist_ok=True)
    pd.concat(daily).to_csv(OUT/"day_differences.csv",index=False)
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/"seed_differences.csv",index=False)
    results=[]
    for (panel,world),g in tab.groupby(["panel","world"]):
        results.append(dict(panel=panel,world=world,n=len(g),lower=(g.point==1).sum(),
                            higher=(g.point==-1).sum(),tradeoff=(g.point==0).sum(),
                            stable_lower=(g.p_lower>=.95).sum(),stable_higher=(g.p_higher>=.95).sum(),
                            stable_tradeoff=(g.p_tradeoff>=.95).sum(),air=g.air.mean(),cost=g.cost.mean()))
    summary=pd.DataFrame(results)
    summary.to_csv(OUT/"summary.csv",index=False)
    print(summary.round(3).to_string(index=False))


if __name__=="__main__":
    main()
