"""Audit held-pair gradient summaries, detached actor updates and matched policy outcomes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from e273.report import load_comparison


def report(source, out):
    metrics, selection, diagnostics = [], [], []
    for seed in range(10,15):
        roots, rules, scores = load_comparison(seed,source,out,("state","weighted"))
        folder = out/f"s{seed}"
        diag = pd.read_csv(folder/"diagnostics.csv").set_index(["method","world","cost"])
        assert len(diag)==18 and diag.index.is_unique
        with np.load(folder/"fit.npz") as f:
            slopes, mse, air = f["slopes"],f["mse"],f["air"]
            assert np.isfinite(f["fits"]).all() and not f["fits"][:,0].any()
        for m,name in enumerate(("reference","state","weighted")):
            mean = slopes[:,m].mean(axis=1)
            with np.load(roots[name]/"direction.npz") as f:
                coef = f["coefficient"]
                obj = (-100*mean[:,0]/air[:,None]) @ coef
                water = mean[:,1:].reshape(4,-1) @ coef
                np.testing.assert_allclose(obj,f["predicted_gain"],atol=1e-7)
                np.testing.assert_allclose(water,f["predicted_water"],atol=1e-7)
                np.testing.assert_allclose(obj.min(),f["dual_bound"],atol=1e-7)
            for j,world in enumerate(("raw","refit")):
                for k,cost in enumerate(("air","nh","do")):
                    pairs = slopes[j,m,:,k,:]
                    # The sum over six pairwise squared distances divided by four equals centered scatter.
                    spread = sum(np.sum((a-b)**2) for i,a in enumerate(pairs) for b in pairs[i+1:])/4
                    row = diag.loc[(name,world,cost)]
                    np.testing.assert_allclose([spread,mse[j,m,:,k].mean()],
                                               [row.gradient_spread,row.held_mse],atol=1e-7)
        metrics.append(scores)
        selection.append(rules)
        diagnostics.append(diag.reset_index())
    m = pd.concat(metrics)
    v = m.groupby(["seed","method"]).passed.all().unstack()
    for control in ("reference","state"):
        v[f"weighted_only_vs_{control}"] = v.weighted & ~v[control]
        v[f"{control}_only"] = v[control] & ~v.weighted
    for name,table in (("metrics",m),("selection",pd.concat(selection)),("diagnostics",pd.concat(diagnostics)),
                       ("verdict",v.reset_index())):
        table.to_csv(out/f"{name}.csv",index=False)
    print(v)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    report(a.source,a.out)
