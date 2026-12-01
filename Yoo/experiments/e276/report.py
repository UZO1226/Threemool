"""Audit matched plant outcomes and mean ammonium for each deterministic one-deviation update."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from e273.report import load_comparison

ARMS = ("immediate","hour","remaining")


def read_run(root,period,world,scale):
    coords=(float(scale),0.,0.)
    name="_".join(v.hex() for v in coords)+".npz"
    with np.load(root/period/world/name) as f:
        np.testing.assert_array_equal(f["theta"],coords)
        return {k:f[k] for k in ("day","member","outcomes","nh4") if k in f}


def concentrations(results,seed,root,period,world,scale):
    baseline=(results/"e201"/world/f"p108_s{seed}/shield_actor_1000.npz" if period=="early"
              else results/"e260_cross/c108_p108"/world/f"s{seed}_1000.npz")
    zero=read_run(root,period,world,0.)
    selected=read_run(root,period,world,scale) if scale else zero
    with np.load(baseline) as f:
        for run in (zero,selected):
            for k in ("day","member"):
                np.testing.assert_array_equal(run[k],f[k])
        before=f["nh4"]
        totals=np.column_stack([np.add.accumulate(.25*f["air"],axis=1)[:,-1],
                                15*(before>4).sum(axis=1),15*(f["max_do"]>2).sum(axis=1)])
        np.testing.assert_array_equal(zero["outcomes"],totals)
    after=selected["nh4"] if scale else before
    assert before.shape==after.shape==(200,95)
    np.testing.assert_array_equal(15*(after>4).sum(axis=1),selected["outcomes"][:,1])
    assert len(np.unique(zero["day"]))==40
    rows=[]
    for day in np.unique(zero["day"])[20:]:
        pick=zero["day"]==day
        assert len(np.unique(zero["member"][pick]))==pick.sum()==5
        rows.append(dict(day=day,base=before[pick].mean(),policy=after[pick].mean(),
                         change=(after[pick]-before[pick]).mean()))
    return rows


def report(source,out):
    metrics,rules,diagnostics,daily=[],[],[],[]
    for seed in range(10,15):
        roots,sel,scores=load_comparison(seed,source,out,ARMS)
        folder=out/f"s{seed}"
        diagnostics.append(pd.read_csv(folder/"diagnostics.csv"))
        with np.load(folder/"fit.npz") as f:
            slopes,air=f["slopes"],f["air"]
            np.testing.assert_array_equal(f["methods"],ARMS)
        for j,name in enumerate(ARMS):
            root=roots[name]
            mean=slopes[:,:,j].sum(axis=1)
            with np.load(root/"direction.npz") as f:
                coef=f["coefficient"]
                gain=-100*(mean[:,0] @ coef)/air
                np.testing.assert_allclose(gain,f["predicted_gain"],atol=1e-7)
                np.testing.assert_allclose(mean[:,1:].reshape(4,-1) @ coef,f["predicted_water"],atol=1e-7)
                np.testing.assert_allclose(gain.min(),f["dual_bound"],atol=1e-7)
            scale=sel.set_index("method").loc[name,"scale"]
            for period in ("early","late"):
                for world in ("raw","refit"):
                    for row in concentrations(source.parent,seed,root,period,world,scale):
                        daily.append(dict(seed=seed,method=name,period=period,world=world,**row))
        rules.append(sel)
        metrics.append(scores)
    m=pd.concat(metrics)
    v=m.groupby(["seed","method"]).passed.all().unstack()
    for control in ("immediate","hour"):
        v[f"only_vs_{control}"]=v.remaining & ~v[control]
        v[f"{control}_only"]=v[control] & ~v.remaining
    days=pd.DataFrame(daily)
    assert len(days)==5*3*4*20
    summary=days.groupby(["seed","method","period","world"])[["base","policy","change"]].mean().reset_index()
    summary["within_005"]=summary.change<=.05
    for name,table in (("metrics",m),("selection",pd.concat(rules)),("diagnostics",pd.concat(diagnostics)),
                       ("daily_nh4",days),("mean_nh4",summary),("verdict",v.reset_index())):
        table.to_csv(out/f"{name}.csv",index=False)
    print(v)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    report(a.source,a.out)
