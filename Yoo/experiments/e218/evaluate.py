"""Score the conditional-floor controls and the marginal-floor timing controls."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
BINS=[2.,3.,3.5,4.,5.]


def scores(path, dates, table=None, first=None):
    with np.load(path) as z:
        np.testing.assert_array_equal(z["day"],np.repeat(dates,5))
        np.testing.assert_array_equal(z["member"],np.tile(range(5),len(dates)))
        air,nh,do=[z[k] for k in ("air","nh4","max_do")]
        assert all(x.shape==(5*len(dates),95) and np.isfinite(x).all() for x in (air,nh,do))
        result=dict(air=air.sum(1)/4,nh=(nh>4).sum(1)*15,do=(do>2).sum(1)*15)
        if table is not None:
            pre=z["before"]
            np.testing.assert_array_equal(pre[:,0],first.astype(np.float32))
            np.testing.assert_array_equal(pre[:,1:],nh[:,:-1].astype(np.float32))
            np.testing.assert_allclose(z["quantiles"],table,atol=1e-8,rtol=0)
            lower=table[np.searchsorted(BINS,pre,side="left"),0]
            requested=z["requested"]
            np.testing.assert_allclose(air,np.maximum(requested,lower),atol=1e-8,rtol=0)
            result.update(at_lower=(np.abs(air-lower)<=1e-7).mean(1)*100,
                          intervention=(requested<lower-1e-7).mean(1)*100)
        return pd.DataFrame(result,index=pd.Index(z["day"],name="day")).groupby(level=0).mean()


def run(root):
    dst=root/"e218"
    inp=pd.read_pickle(root/"e139/main/prefix108/prepared/data.pkl")
    train=pd.concat([inp["data"].loc[d] for d in inp["days"]["train"]])
    b=np.searchsorted(BINS,train.nh4,side="left")
    tab=np.stack([np.percentile(train.air[b==i],[5,50]) for i in range(6)])
    tables, rows, timed=[],[],[]
    replay=pd.read_csv(HERE.parent/"e207/replay.csv").set_index(["model","day"])
    for split in ("early","fit"):
        m=(pd.read_csv(HERE.parent/"e211/dates.csv").query("prefix==108") if split=="early"
           else pd.read_csv(HERE.parent/"e214/dates.csv").query("replay_free"))
        ds=m.day.tolist()
        subsets={"replay":m.loc[m.replay_free,"day"]}
        if split=="early": subsets["all"]=ds
        first=np.repeat([inp["data"].loc[d].nh4.iloc[0] for d in ds],5)
        volume=pd.Series({d:inp["data"].loc[d].air.iloc[:-1].sum()/4 for d in ds})
        for w in ("raw","refit"):
            cell=dst/split/w
            ref=replay.loc[w].loc[ds]
            for seed in [-1,*range(10,15)]:
                for arm in (("q05","median") if seed==-1 else ("actor","rule","shield")):
                    folder="lookup" if seed==-1 else f"s{seed}"
                    t=scores(cell/folder/f"{arm}.npz",ds,tab,first)
                    tables.append(t.reset_index().assign(split=split,model=w,seed=seed,arm=arm))
                    for subset,keep in subsets.items():
                        avg=t.loc[keep].mean()
                        baseline=ref.loc[keep].mean(numeric_only=True)
                        record_air=volume.loc[keep].mean()
                        saved=100*(1-avg.air/record_air)
                        ok=avg.nh<=baseline.nh+1e-7 and avg["do"]<=baseline["do"]+1e-7
                        observed=avg.nh<=baseline.obs_nh+1e-7 and avg["do"]<=baseline.obs_do+1e-7
                        rows.append(dict(split=split,subset=subset,days=len(keep),model=w,seed=seed,arm=arm,
                                         **avg.to_dict(),saved=saved,record_air=record_air,record_nh=baseline.nh,
                                         record_do=baseline["do"],observed_nh=baseline.obs_nh,observed_do=baseline.obs_do,
                                         nh_ok=avg.nh<=baseline.nh+1e-7,do_ok=avg["do"]<=baseline["do"]+1e-7,
                                         air15=saved>=15-1e-9,pass15=ok and saved>=15-1e-9,
                                         pass30=ok and saved>=30-1e-9,observed15=observed and saved>=15-1e-9))
            if split=="early":
                for seed in range(10,15):
                    paths={a:dst/f"timing/{w}/{a}_{seed}.npz" for a in ("constant","scaled","scaled_floor")}
                    paths["shield"]=root/f"e217/early/{w}/s{seed}/shield.npz"
                    if seed==10: paths["lower_only"]=dst/f"timing/{w}/lower_only_10.npz"
                    for name,file in paths.items():
                        t=scores(file,ds)
                        if name not in ("shield","lower_only"):
                            with np.load(paths["shield"]) as z,np.load(file) as y:
                                np.testing.assert_allclose(z["air"].sum(1)/4,y["air"].sum(1)/4,atol=1e-6,rtol=0)
                        for subset,keep in subsets.items():
                            timed.append(dict(subset=subset,model=w,seed=seed,arm=name,**t.loc[keep].mean().to_dict()))
    result=pd.DataFrame(rows)
    keys=["split","subset","arm"]
    flags=["air15","nh_ok","do_ok","pass15","pass30","observed15"]
    counts=result.groupby([*keys,"seed"])[flags].all().groupby(keys).sum().reset_index()
    for name,data in (("daily",pd.concat(tables)),("results",result),("decisions",counts),("timing",pd.DataFrame(timed))):
        data.to_csv(dst/f"{name}.csv",index=False)
    print(counts.to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
