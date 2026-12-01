"""Score a frozen candidate catalog on common dates, water metrics and air volumes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def files(root,period,w):
    e217=root/f"e217/{period}/{w}"
    e218=root/f"e218/{period}/{w}"
    e219=root/f"e219/{period}/{w}"
    for s in range(10,15):
        if period=="early":
            for arch,arms in ((199,["actor","high_cut","selector"]),(201,["shield_actor","shield_selector"])):
                for a in arms:
                    scales=[800,900,1000,1100,1250] if a.endswith("actor") else [-500,-125,0,125,500]
                    for k in scales:
                        key=f"{a}_{k}"
                        yield f"e{arch}_{key}",s,root/f"e{arch}/{w}/p108_s{s}/{key}.npz"
            yield "no_floor_rule",s,root/f"e211/{w}/p108_s{s}/rule_40_250_1.npz"
            yield "dwell_actor12",s,root/f"e221/{w}/actor/s{s}_n12.npz"
            yield "matched",s,root/f"e222/{period}/{w}/matched{s}.npz"
        else:
            yield "e199_actor_1000",s,root/f"e214/{w}/s{s}/actor.npz"
            yield "no_floor_rule",s,root/f"e214/{w}/s{s}/two_sided.npz"
        for a in ["actor","rule","shield"]:
            if period=="early" or a!="shield":
                yield f"marginal_{a}",s,e217/f"s{s}/{a}.npz"
            yield f"conditional_{a}",s,e218/f"s{s}/{a}.npz"
    for s in range(8):
        for a in ["ppo","full","frozen"]:
            yield f"history_{a}",s,e219/f"s{s}/{a}.npz"
        if period=="early":
            for k in (6,9,12):
                yield f"dwell_ppo{k}",s,root/f"e221/{w}/ppo/s{s}_n{k}.npz"
    if period=="early":
        for k in (6,9,12):
            yield f"dwell_lookup{k}",-1,root/f"e221/{w}/lookup/s-1_n{k}.npz"
        for a in ("q05_shield","median_shield"):
            yield a,-1,e219/f"lookup/{a}.npz"
    for a in ("record","record_floor"):
        yield a,-1,e217/f"record/{a}.npz"
    for a in ("q05","median"):
        yield a,-1,e218/f"lookup/{a}.npz"
    yield "q05_rule",-1,e219/"lookup/q05_rule.npz"
    for a in ["q25","q40","record95","record90","record85"]:
        yield a,-1,root/f"e222/{period}/{w}/{a}.npz"


def scores(path, ds, weight):
    with np.load(path) as z:
        mask=np.isin(z["day"],ds)
        np.testing.assert_array_equal(z["day"][mask],np.repeat(ds,5))
        np.testing.assert_array_equal(z["member"][mask],np.tile(range(5),len(ds)))
        air,nh,do=(z[k][mask] for k in ("air","nh4","max_do"))
    assert all(v.shape==(len(ds)*5,95) and np.isfinite(v).all() for v in (air,nh,do))
    return dict(air=air.sum(1).mean()/4,mean=nh.mean(),weighted=np.average(nh,weights=weight),
                p90=np.quantile(nh,.90),band=100*((nh>=3)&(nh<=4)).mean(),
                nh=15*(nh>4).sum(1).mean(),do=15*(do>2).sum(1).mean())


def run(root):
    dst=root/"e222"
    d=pd.read_pickle(root/"e139/main/prefix108/prepared/data.pkl")
    subsets={34:pd.read_csv(HERE.parent/"e211/dates.csv").query("prefix==108 and replay_free").day.tolist(),
             40:d["days"]["val"],85:pd.read_csv(HERE.parent/"e214/dates.csv").query("replay_free").day.tolist()}
    rows=[];inputs=set()
    for n,ds in subsets.items():
        assert len(ds)==n
        Q=np.repeat(np.stack([d["data"].loc[x].q_in.to_numpy()[1:] for x in ds]),5,axis=0)
        period="fit" if n==85 else "early"
        for w in ("raw","refit"):
            b=scores(root/f"e217/{period}/{w}/record/record.npz",ds,Q)
            record_volume=sum(d["data"].loc[x].air.iloc[:-1].sum() for x in ds)/(4*n)
            np.testing.assert_allclose(record_volume,b['air'],atol=1e-6,rtol=0)
            for arm,s,p in files(root,period,w):
                t=scores(p,ds,Q)
                inputs.add(p)
                saved=100*(1-t["air"]/record_volume)
                dm=t["mean"]-b["mean"]
                water=t["nh"]<=b["nh"]+1e-7 and t["do"]<=b["do"]+1e-7
                base=saved>=5-1e-9 and water
                rows.append(dict(days=n,model=w,arm=arm,seed=s,**t,saved=saved,delta_mean=dm,
                                 air5=saved>=5-1e-9,water=water,within05=dm<=.05+1e-9,
                                 pass05=base and dm<=.05+1e-9,pass0=base and dm<=1e-9))
    t=pd.DataFrame(rows)
    assert not t.duplicated(["days","arm","seed","model"]).any()
    assert (t.groupby(["days","arm","seed"]).size()==2).all()
    t.to_csv(dst/"results.csv",index=False)
    flags=["air5","water","within05","pass05","pass0"]
    g=t.groupby(["days","arm","seed"])[flags].all()
    g.to_csv(dst/"joint.csv")
    c=g.groupby(level=["days","arm"]).sum()
    c['seeds']=g.groupby(level=['days','arm']).size()
    c['eligible']=(c.pass05>=np.ceil(.8*c.seeds)) & ~c.index.get_level_values('arm').isin(['matched','record'])
    c.to_csv(dst/"counts.csv")
    m=t.query("arm=='matched'").set_index(['days','model','seed'])
    a=t.query("arm=='dwell_actor12'").set_index(['days','model','seed'])
    np.testing.assert_allclose(m.air,a.air,atol=1e-6,rtol=0)
    diff=m[["mean","weighted","p90","nh","do","air"]]-a[["mean","weighted","p90","nh","do","air"]]
    diff.to_csv(dst/"matched.csv")
    (dst/"sources.txt").write_text(''.join(str(p.relative_to(root))+'\n' for p in sorted(inputs)))
    print('rows',len(t),'source files',len(inputs),'eligible by days',c.groupby(level='days').eligible.sum().to_dict())
    print(c[c.eligible].to_string())
    print('matched improvement >=0.30 in both models:',(diff['mean']>=.30-1e-9).groupby(level=['days','seed']).all().groupby(level='days').sum().to_dict())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
