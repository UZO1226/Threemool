"""Compare decision differences to those of the same checkpoint on measured inputs."""
import runpy
import numpy as np
import pandas as pd
from sensors import HERE,OUT,TABLES,WORLDS,ARMS,allowed_days


def main():
    days = allowed_days()
    daily = np.empty((2,8,3,33,7))
    metrics = ("sim_mae","nh_swap_mae","other_swap_mae","nh_contrib","other_contrib","sim_bias","measured_proposal")
    for w,world in enumerate(WORLDS):
        for s in range(8):
            with np.load(OUT/f"{world}_{s}.npz") as z:
                q = z["commands"]
            errors = np.abs(q[:,:3]-q[:,3:4])
            base,nh,other = errors.transpose(1,0,2,3)
            n_con = (base-nh+other)/2
            o_con = (base-other+nh)/2
            np.testing.assert_allclose(n_con+o_con,base,rtol=0,atol=1e-8)
            vals = np.stack([base,nh,other,n_con,o_con,q[:,0]-q[:,3],q[:,3]],axis=-1)
            daily[w,s] = vals.reshape(3,33,5,95,7).mean((2,3))
    means = daily.mean(3)
    cond = np.stack([means[...,0]>0,means[...,1]<=means[...,0]/2,means[...,1]<means[...,2]],axis=-1).all(axis=0)
    rows = []
    for s in range(8):
        for a,arm in enumerate(ARMS):
            checks = cond[s,a]
            rows.append([arm,s,*checks,checks.all()])
    TABLES.mkdir(exist_ok=True,parents=True)
    sd = pd.DataFrame(rows,columns="arm seed positive halved better joint".split())
    sd.to_csv(TABLES/"seeds.csv",index=False)
    levels = pd.DataFrame(means.mean(1).reshape(-1,7),index=pd.MultiIndex.from_product([WORLDS,ARMS],names=["world","arm"]),columns=metrics)
    levels.to_csv(TABLES/"levels.csv")
    dates = runpy.run_path(str(HERE.parent/"e1121/report.py"))["weights"](np.array(days))
    seeds = np.vstack([np.arange(8),np.random.default_rng(198).integers(8,size=(399,8))])
    gap = daily[...,1]-daily[...,2]
    draws = np.stack([np.einsum("wsad,d->wa",gap[:,ss],ww)/8 for ss,ww in zip(seeds,dates)])
    rows = [[world,arm,draws[0,w,a],*np.quantile(draws[1:,w,a],[.025,.975])] for w,world in enumerate(WORLDS) for a,arm in enumerate(ARMS)]
    pd.DataFrame(rows,columns="world arm delta_mae lo hi".split()).to_csv(TABLES/"contrasts.csv",index=False)
    print(levels.round(2))
    print(sd.groupby("arm")[["positive","halved","better","joint"]].sum())


if __name__=="__main__":
    main()
