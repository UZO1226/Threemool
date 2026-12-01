"""Compute paired daily and period outcomes from every saved replay."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path("/home/jio/fcsrl_src/results")
OUT=ROOT/"e231"
LIMIT=np.array([.05+1e-12,0.,0.])


def stats(trace):
    return np.stack([trace[...,0].sum(-1)*.25, trace[...,1].mean(-1),
                     (trace[...,1]>4).sum(-1)*15,(trace[...,2]>2).sum(-1)*15],axis=-1)


def summarize():
    daily=[]; period=[]; transferred=[]
    for w in ("raw","refit"):
        for split in ("train","dev"):
            for mode in ("feedback","record"):
                folder=OUT/w/split/mode
                with np.load(folder/"base.npz") as z:
                    days,m=z["day"],z["member"]
                    b=stats(z["trace"])
                assert len(set(zip(days,m)))==len(days)==(432 if split=="train" else 170)
                nmem=m.max()+1
                for key in ("1e-06","0.0001","0.001","0.01","minus","plus"):
                    with np.load(folder/f"{key}.npz") as z:
                        v=z["metrics"]
                        scales=z["scales"]
                        np.testing.assert_allclose(v[:nmem],stats(z["check"]),rtol=0,atol=1e-10)
                    assert v.shape==(len(m),1 if key in ("minus","plus") else 8,4)
                    assert np.all(scales[:,:,-1]==1) and np.isfinite(v).all()
                    np.testing.assert_array_equal(scales[::nmem].repeat(nmem,axis=0),scales)
                    gap=v[:,:,1:]-b[:,None,1:]
                    failed=gap>LIMIT
                    any_failed=failed.any(-1)
                    air=100*(1-v[:,:,0]/b[:,None,0])
                    daily.append((w,split,mode,key,len(m),len(m)*v.shape[1],any_failed.mean(),*failed.mean((0,1)),
                                  any_failed.mean(0).min(),any_failed.mean(0).max(),air.std(),gap[:,:,0].std()))
                    if split=="dev" and key=="0.001":
                        with np.load(ROOT/f"e229/eval/{w}/controls.npz") as z:
                            np.testing.assert_array_equal(z["day"],days)
                            np.testing.assert_array_equal(z["member"],m)
                            ref=stats(z["record"])
                        for member in range(nmem):
                            ix=m==member
                            nh=gap[ix,:,0].mean(0)
                            passed=((v[ix,:,1:]-ref[ix,None,1:]).mean(0)<=LIMIT).all(-1)
                            basepass=((b[ix,1:]-ref[ix,1:]).mean(0)<=LIMIT).all()
                            period.append((w,mode,member,np.ptp(nh),np.ptp(air[ix].mean(0)),int(passed.sum()),
                                           bool(basepass),int(np.sum(basepass!=passed))))
                if split=="dev" and mode=="feedback":
                    with np.load(folder/"selected.npz") as z:
                        v=stats(z["trace"]); scales=z["scales"]
                    np.testing.assert_array_equal(scales.reshape(17,2,5,8)[:,0],scales.reshape(17,2,5,8)[:,1])
                    for keep in (0,1):
                        ix=(np.arange(len(m))//5)%2==keep
                        fail=((v[ix,1:]-b[ix,1:])>LIMIT).any(1)
                        air=100*(1-v[ix,0]/b[ix,0])
                        transferred.append((w,"selection" if keep==0 else "next",air.mean(),(~fail).sum(),
                                            (~fail.reshape(-1,5)).all(1).sum(),(v[ix,1]-b[ix,1]).mean()))
    tables=[
        ("sensitivity",daily,"world split control perturbation cells trajectories failure mean_nh nh_minutes do_minutes min_draw max_draw air_sd nh_sd"),
        ("period",period,"world control member range_nh range_air passes neutral_pass changed"),
        ("transfer",transferred,"world dates saving water_cells water_days mean_nh"),
    ]
    for name,rows,cols in tables:
        df=pd.DataFrame(rows,columns=cols.split())
        df.to_csv(OUT/f"{name}.csv",index=False)
        if name=="sensitivity":df=df[df.perturbation=="0.001"]
        print(df.round(5).to_string(index=False))


if __name__=="__main__":
    summarize()
