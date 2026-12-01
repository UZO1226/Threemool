"""Verify sign-equivalence counts and independently reconstruct the four policy comparisons."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from e273.report import load_comparison
from e272.report import read_scores


def paired_days(roots,rules,metrics):
    rows = []
    for row in metrics.itertuples(index=False):
        root = roots[row.method]
        alpha = rules.set_index("method").loc[row.method,"scale"]
        base = read_scores(root,row.period,row.world,[0.,0.,0.])
        changed = read_scores(root,row.period,row.world,[alpha,0.,0.])
        assert len(base)==20 and base.index.equals(changed.index)
        delta = changed-base
        np.testing.assert_allclose(delta.mean(), [row.air,row.nh,row.do], rtol=0,atol=1e-7)
        saving = -100*delta.air/base.air
        np.testing.assert_allclose(-100*delta.air.sum()/base.air.sum(),row.saving_pct, atol=1e-7)
        rows.append(delta.assign(seed=row.seed,method=row.method,period=row.period,world=row.world,
                                 base_air=base.air,saving_pct=saving).reset_index())
    return pd.concat(rows,ignore_index=True)


def report(source,out,seed_only=None):
    arms=("capg","clip_reflect","shield_reflect")
    selection, scores, diag, days = [],[],[],[]
    seeds=range(10,15) if seed_only is None else (seed_only,)
    for seed in seeds:
        roots,rules,metrics=load_comparison(seed,source,out,arms)
        folder=out/f"s{seed}"
        diagnostics=pd.read_csv(folder/"diagnostics.csv").set_index(["world","method"])
        assert len(diagnostics)==8 and diagnostics.index.is_unique
        with np.load(folder/"fit.npz") as f:
            a,slopes=f["air"],f["slopes"]
        for j,world in enumerate(("raw","refit")):
            n,tail,clip,guard=0,0,0,0
            for i in range(4):
                name=f"{world}_pair{i}.npz"
                with np.load(source/f"s{seed}"/name) as old, np.load(folder/name) as shadow:
                    cmd=old["proposal"]
                    n+=cmd.size
                    tail+=(np.abs(cmd)==1).sum()
                    first=shadow["opposite_proposal"]==cmd
                    second=shadow["opposite_air"]==old["air"]
                    assert not (first & ~second).any()
                    clip+=first.sum()
                    guard+=second.sum()
            assert n==45600
            for m,(method,root) in enumerate(roots.items()):
                row=diagnostics.loc[(world,method)]
                np.testing.assert_array_equal([n,tail,clip,guard,guard-clip],
                    row[["steps","clipped","clip_same","shield_same","extra_same"]].to_numpy())
                pair=slopes[j,:,m]
                scatter=sum(((v-w)**2).sum(axis=1) for k,v in enumerate(pair) for w in pair[k+1:])/4
                np.testing.assert_allclose(scatter,row[["air_scatter","nh_scatter","do_scatter"]].to_numpy())
                with np.load(root/"direction.npz") as f:
                    theta=f["coefficient"]
                    cost=pair.mean(axis=0) @ theta
                    np.testing.assert_allclose([-100*cost[0]/a[j],*cost[1:]],
                         [f["predicted_gain"][j],*f["predicted_water"][2*j:2*j+2]],atol=1e-7)
        scores.append(metrics)
        days.append(paired_days(roots,rules,metrics))
        selection.append(rules)
        diag.append(diagnostics.reset_index())
    m=pd.concat(scores)
    v=m.groupby(["seed","method"]).passed.all().unstack()
    for control in ("reference","capg","clip_reflect"):
        v[f"only_vs_{control}"]=v.shield_reflect & ~v[control]
        v[f"{control}_only"]=v[control] & ~v.shield_reflect
    daily=pd.concat(days,ignore_index=True)
    assert len(daily)==len(seeds)*4*4*20
    if seed_only is None:
        for title,frame in (("metrics",m),("selection",pd.concat(selection)),("diagnostics",pd.concat(diag)),
                            ("daily",daily),("verdict",v.reset_index())):
            frame.to_csv(out/f"{title}.csv",index=False)
    print(v)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15),help="Verify one completed seed without publishing aggregate tables")
    a=p.parse_args()
    report(a.source,a.out,a.seed)
