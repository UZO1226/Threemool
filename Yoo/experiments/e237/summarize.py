"""Aggregate within dates and within the eight common perturbations."""
import numpy as np
import pandas as pd
from replay import HERE, OUT, base


def score(v,ref):
    return np.column_stack([100*(1-v[:,:,0]/ref[:,0]).mean(1), (v[:,:,1:]-ref[:,1:]).mean(1)])


def passed(v):
    return ((v[...,0]>=1) & (v[...,1]<=.05) & (v[...,2]<=1860/432+1e-12) &
            (v[...,3]<=720/432+1e-12))


def main():
    rows, draws = [], []
    for world in ("raw","refit"):
        with np.load(base.ROOT / "e236" / f"{world}_neutral.npz") as z:
            days = z["day"]
            ref = base.metrics(z["trace"][0])
        files = sorted((OUT/world).glob("*.npz"))
        assert len(files)==29
        for path in files:
            name, seed = path.stem.split("_")
            with np.load(path) as z:
                np.testing.assert_array_equal(z["day"],days)
                u,b,q=z["requested"],z["neutral_request"],float(z["q"])
                hit = u < np.minimum(b,q)-1e-9
                pre = z["before"]
                post = np.array([base.metrics(h) for h in z["trace"]])
                for mode, v in (("before",pre),("after",post)):
                    d = score(v,ref)
                    mean = d[1:].mean(0)
                    do_days=(v[1:,:,-1]-ref[:,-1]).mean(0)
                    rows.append(dict(world=world,name=name,seed=int(seed),mode=mode,save=mean[0],nh=mean[1],
                                     nh_min=mean[2],do_min=mean[3],joint=passed(mean),draws=passed(d[1:]).sum(),
                                     hit=hit[1:].mean() if mode=="after" else np.nan,
                                     do_aug28=do_days[days=="2021-08-28"].item(),do_total=do_days.sum()))
                    for i,x in enumerate(d,-1):
                        draws.append([world,name,seed,mode,i,*x])
    pd.DataFrame(rows).to_csv(HERE/"results.csv",index=False)
    pd.DataFrame(draws,columns=["world","name","seed","mode","draw","save","nh","nh_min","do_min"]).to_csv(OUT/"draws.csv",index=False)


if __name__ == "__main__":
    main()
