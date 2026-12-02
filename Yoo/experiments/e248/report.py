"""Score the current-input teacher with matched perturbations grouped by date."""
import numpy as np
import pandas as pd
from teacher import HERE, OUT, planner


def absolute_ok(x):
    return (x[...,0]>=1)&(x[...,1]<=.05)&(x[...,2]<=1860/432)&(x[...,3]<=720/432)


def main():
    results, members, draws = [], [], []
    for world in ("raw","refit"):
        relative = []
        with np.load(planner.timing.OUT/f"{world}_dev_0_0.npz") as neutral:
            for i,seed in enumerate(planner.timing.DRAWS):
                with np.load(OUT/f"{world}_dev_{seed}.npz") as z:
                    np.testing.assert_array_equal(z["day"], neutral["day"])
                    np.testing.assert_array_equal(z["member"], neutral["member"])
                    a, ref = z["metrics"], neutral["metrics"][i]
                rel = a-ref[None]
                rel[:,:,0] = 100*(1-a[:,:,0]/ref[None,:,0])
                rel = rel.reshape(2,34,5,4)
                relative.append(rel)
                diff = (rel[0]-rel[1]).mean((0,1))
                draws.append(dict(world=world,draw=seed,save=diff[0],nh=diff[1],nh_minutes=diff[2],do_minutes=diff[3]))
        for label, by_day in [("clean",relative[0]),("jitter",np.mean(relative[1:],axis=0))]:
            by_member=by_day.mean(axis=1)
            for arm, group in zip(("teacher","fixed"),by_member):
                for m,x in enumerate(group):
                    members.append(dict(world=world,mode=label,arm=arm,member=m,save=x[0],nh=x[1],nh_minutes=x[2],do_minutes=x[3],passed=int(absolute_ok(x))))
            absolute=by_member[0].mean(0)
            delta=(by_day[0]-by_day[1]).mean(1)
            n=len(delta); rng=np.random.default_rng(248)
            starts=rng.integers(n,size=(5000,(n+3)//4))
            ids=((starts[:,:,None]+np.arange(4))%n).reshape(5000,-1)[:,:n]
            lo,hi=np.quantile(delta[ids].mean(1),[.025,.975],axis=0)
            save,nh,nhm,dom=delta.mean(0)
            primary=save>=.3 and lo[0]>0 and hi[1]<=.01
            safe=hi[3]<=.5
            operational=bool(absolute_ok(absolute))
            results.append(dict(world=world,mode=label,save=save,save_lo=lo[0],save_hi=hi[0],nh=nh,nh_lo=lo[1],nh_hi=hi[1],nh_minutes=nhm,
                                do_minutes=dom,do_lo=lo[3],do_hi=hi[3],absolute_members=int(absolute_ok(by_member[0]).sum()),
                                primary=int(primary),do_pass=int(safe),absolute_pass=int(operational),all_pass=int(primary and safe and operational)))
    for name, table in (("criteria",results),("members",members),("draws",draws)):
        pd.DataFrame(table).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    main()
