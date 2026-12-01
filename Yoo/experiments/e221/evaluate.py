"""Score water and air relative to recorded replay and each controller without dwell limits."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def paired_file(root, world, arm, seed):
    if arm=="actor":
        return root/f"e218/early/{world}/s{seed}/shield.npz"
    if arm=="lookup":
        return root/f"e219/early/{world}/lookup/q05_shield.npz"
    return root/f"e219/early/{world}/s{seed}/ppo.npz"


def metrics(z):
    return pd.DataFrame(dict(day=z["day"], air=z["air"].sum(1)/4,
                             nh=15*(z["nh4"]>4).sum(1), do=15*(z["max_do"]>2).sum(1)))


def run(root):
    out=root/"e221"
    recorded=pd.read_pickle(root/"e139/main/prefix108/prepared/data.pkl")
    dates=recorded["days"]["val"]
    clean=pd.read_csv(HERE.parent/"e211/dates.csv").query("prefix==108 and replay_free").day.tolist()
    replay=pd.read_csv(HERE.parent/"e207/replay.csv").set_index(["model","day"])
    air=pd.Series({d:recorded["data"].loc[d].air.to_numpy()[:-1].sum()/4 for d in dates})
    aggregate, daily = [], []
    for world in ["raw","refit"]:
        for arm,seeds in [("actor",range(10,15)),("lookup",[-1]),("ppo",range(8))]:
            for seed in seeds:
                with np.load(paired_file(root,world,arm,seed)) as base:
                    base_scores=metrics(base)
                    before=base_scores.groupby("day").mean()
                for n in ([12] if arm=="actor" else [12,9,6]):
                    with np.load(out/f"{world}/{arm}/s{seed}_n{n}.npz") as z:
                        np.testing.assert_array_equal(z["day"],np.repeat(dates,5))
                        np.testing.assert_array_equal(z["member"],np.tile(range(5),40))
                        t=metrics(z)
                        t["triggers"]=z["trigger"].sum(1)
                        t["steps"]=z["forcing"].sum(1)
                        t["direct_extra"]=(z["air"]-z["base"]).sum(1)/4
                        t["affected"]=z["trigger"].any(1)
                    t=t.groupby("day").mean()
                    for key in ["nh","do","air"]:
                        t["delta_"+key]=t[key]-before[key]
                    daily.append(t.reset_index().assign(arm=arm,model=world,seed=seed,cap=n))
                    for ds in [clean,dates]:
                        avg=t.loc[ds].mean()
                        ref=replay.loc[world].loc[ds].mean(numeric_only=True)
                        v=air.loc[ds].mean()
                        saved=100*(1-avg.air/v)
                        water=avg.nh<=ref.nh+1e-7 and avg["do"]<=ref["do"]+1e-7
                        aggregate.append(dict(days=len(ds),model=world,arm=arm,seed=seed,cap=n,
                                              **avg.to_dict(),saved=saved,record_air=v,record_nh=ref.nh,
                                              record_do=ref["do"],air10=saved>=10-1e-9,nh_ok=avg.nh<=ref.nh+1e-7,
                                              do_ok=avg["do"]<=ref["do"]+1e-7,pass10=water and saved>=10-1e-9,
                                              pass15=water and saved>=15-1e-9))
    results=pd.DataFrame(aggregate)
    joint=results.groupby(["days","arm","cap","seed"])[["air10","nh_ok","do_ok","pass10","pass15"]].all()
    counts=joint.groupby(level=["days","arm","cap"]).sum().reset_index()
    for name,t in [("results",results),("joint",joint.reset_index()),("counts",counts),("daily",pd.concat(daily))]:
        t.to_csv(out/f"{name}.csv",index=False)
    print(counts.to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
