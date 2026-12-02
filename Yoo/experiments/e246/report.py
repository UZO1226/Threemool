"""Evaluate matched daily operations and the four predeclared conditions."""
import numpy as np
import pandas as pd
from gate import HERE, OUT, timing


def main():
    criteria, arms = [], []
    for world in ("raw","refit"):
        for split in ("train","dev"):
            with np.load(OUT/f"{world}_{split}.npz") as z:
                days = z["day"]
                n = len(days)//5
                gate, placebo = z["metrics"].transpose(1,0,2,3)
                decisions = z["decisions"]
                metrics = {"gate":gate, "placebo":placebo}
            for arm,g,p in [("neutral",0,0),("cut",1,0),("front",1,1)]:
                with np.load(timing.OUT/f"{world}_{split}_{g}_{p}.npz") as z:
                    np.testing.assert_array_equal(days,z["day"])
                    metrics[arm] = z["metrics"]
            daily = {}
            for arm,a in metrics.items():
                rel = a-metrics["neutral"]
                rel[:,:,0] = 100*(1-a[:,:,0]/metrics["neutral"][:,:,0])
                for mode, part in [("clean",rel[:1]),("jitter",rel[1:])]:
                    day = part.reshape(-1,n,5,4).mean(axis=(0,2))
                    saving,nh,nhm,dom=day.mean(0)
                    arms.append(dict(world=world,split=split,arm=arm,mode=mode,save_pct=saving,nh=nh,
                                     nh_minutes=nhm,do_minutes=dom))
                    if mode=="jitter":
                        daily[arm]=day
            gap = daily["gate"]-daily["front"]
            sham = daily["gate"]-daily["placebo"]
            rng=np.random.default_rng(246)
            starts=rng.integers(n,size=(5000,(n+3)//4))
            blocks=((starts[:,:,None]+np.arange(4))%n).reshape(5000,-1)[:,:n]
            dlo,dhi=np.quantile(gap[:,3][blocks].mean(1),[.025,.975])
            plo,phi=np.quantile(sham[:,3][blocks].mean(1),[.025,.975])
            cut=daily["cut"][:,1].mean()
            full_gain=cut-daily["front"][:,1].mean()
            retention=(cut-daily["gate"][:,1].mean())/full_gain if full_gain>0 else np.nan
            saving,nh,nhm,dom=gap.mean(0)
            flags=[dhi<0,retention>=.7,saving>=-.1,sham[:,3].mean()<0]
            freq=decisions[1:].sum(axis=(0,1,2,3))
            criteria.append(dict(world=world,split=split,days=n,gate_frequency=freq[2]/freq[0],
                                 placebo_frequency=freq[3]/freq[1],do_change=dom,do_lo=dlo,do_hi=dhi,
                                 nh_change=nh,nh_minutes=nhm,nh_retained=retention,save_change_pp=saving,
                                 placebo_do_change=sham[:,3].mean(),placebo_lo=plo,placebo_hi=phi,
                                 do_pass=int(flags[0]),nh_pass=int(flags[1]),air_pass=int(flags[2]),
                                 placebo_pass=int(flags[3]),all_pass=int(all(flags))))
    pd.DataFrame(arms).to_csv(HERE/"arms.csv",index=False)
    pd.DataFrame(criteria).to_csv(HERE/"criteria.csv",index=False)


if __name__=="__main__":
    main()
