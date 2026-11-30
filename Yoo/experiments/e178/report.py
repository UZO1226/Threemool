"""Compare fixed maps with their training-free controls on paired training seeds."""
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd

OUT=Path("/home/jio/fcsrl_src/results/e178/main")
SIGNS=np.array(list(product((-1,1),repeat=8)))
REFS=("full","mean","frozen")


def measure(raw,source):
    a,n,d,p=(raw[k] for k in ("air","nh4","do","proposed"))
    assert a.shape==n.shape==d.shape==p.shape==(200,95)
    np.testing.assert_array_equal(raw["member"],np.tile(np.arange(5),40))
    dates=pd.date_range("2021-10-01",periods=40).strftime("%Y-%m-%d")
    np.testing.assert_array_equal(raw["day"],np.repeat(dates,5))
    nc=(n>4).sum(1)
    dc=(d>2).sum(1)
    return pd.DataFrame(dict(date=raw["day"], member=raw["member"],air=.25*a.sum(1),
                             cost=nc+dc,nh4_min=15*nc,do_min=15*dc,excess=.25*np.maximum(n-4,0).sum(1),
                             abs_change=np.abs(a-p).mean(1),outside_pct=((p<source[0])|(p>source[-1])).mean(1)*100))


def main():
    data=[]
    for seed in range(8):
        folder=OUT/f"seed_{seed}"
        with np.load(folder/"calibration.npz") as cal:
            source=cal["source"]
            assert cal["full"].shape==cal["frozen"].shape==(740,95)
            assert len(cal["dates"])==148 and cal["dates"][-1]=="2021-09-30"
        for world in ("v11","past148"):
            for arm in ("full","mean","mapped","frozen"):
                with np.load(folder/f"{world}_{arm}.npz") as raw:
                    data.append(measure(raw,source).assign(world=world,arm=arm,seed=seed))
    all_rows=pd.concat(data,ignore_index=True)
    all_rows.to_csv(OUT/"episodes.csv",index=False)
    values=["air","cost","nh4_min","do_min","excess","abs_change","outside_pct"]
    ops=all_rows.groupby(["world","arm","seed"])[values].mean()
    ops.to_csv(OUT/"operating_points.csv")
    summary=ops.groupby(["world","arm"]).mean()
    summary["within_budget_seeds"]=(ops.cost<=12).groupby(["world","arm"]).sum()
    summary.to_csv(OUT/"summary.csv")
    pairs,tests=[],[]
    for world in ("v11","past148"):
        for ref in REFS:
            diff=ops.loc[(world,"mapped")]-ops.loc[(world,ref)]
            pairs.append(diff.assign(world=world,reference=ref).reset_index())
            counts=(diff.cost*200).round().astype(int).to_numpy()
            np.testing.assert_allclose(counts,200*diff.cost,atol=1e-8,rtol=0)
            p=float((abs(SIGNS@counts)>=abs(counts.sum())).mean())
            means=diff[values[:5]].mean()
            passed=(means.cost<0 and p<=.05 and (means[["air","nh4_min","do_min","excess"]]<=0).all())
            tests.append(dict(world=world,reference=ref,**means.to_dict(),p_cost=p,
                              favorable_seeds=int((counts<0).sum()),passed=bool(passed)))
    tab=pd.DataFrame(tests)
    tab.to_csv(OUT/"tests.csv",index=False)
    pd.concat(pairs).to_csv(OUT/"paired.csv",index=False)
    main_pass=bool(tab[tab.reference.isin(["full","mean"])].passed.all())
    outcome=dict(closed_loop_improvement=main_pass,beats_teacher=bool(tab[tab.reference=="frozen"].passed.all()))
    (OUT/"decision.json").write_text(json.dumps(outcome,indent=2)+"\n")
    print(summary.round(3).to_string(),tab.round(3).to_string(index=False),outcome,sep="\n")


if __name__=="__main__":
    main()
