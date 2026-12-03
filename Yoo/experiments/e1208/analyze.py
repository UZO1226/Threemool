"""Compare reduced-budget policies to full-budget and equal-budget schedules."""
import runpy
import numpy as np
import pandas as pd
from budget import HERE,OUT,TABLES,WORLDS,ARMS,allowed_days

weights=runpy.run_path(str(HERE.parent/"e1121/report.py"))["weights"]
PAIRS=((2,0),(3,0),(1,0),(2,3),(2,1),(3,1))


def main():
    dates=allowed_days()
    daily=np.empty((2,8,4,len(dates),3))
    edits=[]
    for w,world in enumerate(WORLDS):
        for seed in range(8):
            with np.load(OUT/f"{world}_{seed}.npz") as z:
                np.testing.assert_equal(z["days"],dates)
                air,nh,do,raw=z["values"].transpose(3,0,1,2)
            ep=np.stack([air.sum(-1)*.25,15*(nh>4).sum(-1),15*(do>2).sum(-1)],axis=-1)
            daily[w,seed]=ep.reshape(4,len(dates),5,3).mean(2)
            ends=(np.arange(95)%4==3)|(np.arange(95)==94)
            changed=abs(air-raw)>1e-7
            for a in range(2,4):
                edits.append([world,seed,ARMS[a],changed[a].mean(),changed[a,:,~ends].mean(),changed[a,:,ends].mean(),ends.mean()])
    TABLES.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(edits,columns="world seed arm changed interior_changed last_changed forced_last".split()).to_csv(TABLES/"commands.csv",index=False)
    means=daily.mean(3)
    quality=means[...,1:]
    gate1=(quality[:,:,2]<=quality[:,:,0]).all((0,2))
    gate2=(quality[:,:,2]<quality[:,:,3]).all((0,2))
    gates=pd.DataFrame(dict(seed=range(8),maintains=gate1,beats_frozen=gate2,joint=gate1&gate2))
    gates.to_csv(TABLES/"seeds.csv",index=False)
    rng=np.random.default_rng(198)
    seed_draws=np.vstack([np.arange(8),rng.integers(8,size=(399,8))])
    samples=np.array([np.einsum("wsadk,d->wak",daily[:,ss],ww)/8 for ss,ww in zip(seed_draws,weights(np.array(dates)))])
    records=[]
    for a,b in PAIRS:
        dif=samples[:,:,a]-samples[:,:,b]
        for w,world in enumerate(WORLDS):
            for k,metric in enumerate(("air_m3","nh4_min","do_min")):
                lo,hi=np.percentile(dif[1:,w,k],[2.5,97.5])
                records.append([ARMS[a],ARMS[b],world,metric,dif[0,w,k],lo,hi])
    pd.DataFrame(records,columns="arm reference world metric difference lo hi".split()).to_csv(TABLES/"contrasts.csv",index=False)
    levels=pd.DataFrame(means.mean(1).reshape(8,3),index=pd.MultiIndex.from_product([WORLDS,ARMS],names=["world","arm"]),columns=["air_m3","nh4_min","do_min"])
    levels.to_csv(TABLES/"levels.csv")
    print(levels.round(2))
    print(gates.to_string(index=False))
    print("joint",gates.joint.sum(),"/ 8; gate",bool(gates.joint.sum()>=7))


if __name__=="__main__":
    main()
