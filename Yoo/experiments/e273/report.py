"""Reconstruct the original, uniformly rescaled, and reoptimized deterministic comparisons."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from e272.report import verify


def load_comparison(seed, source, out, arms):
    old, new = source/f"s{seed}", out/f"s{seed}"
    roots = {"reference": old/"full", **{name: new/name for name in arms}}
    merged = []
    for table in ("selection", "metrics"):
        ref = pd.read_csv(old/f"{table}.csv").query('method=="full"').assign(method="reference")
        local = pd.read_csv(new/f"{table}.csv")
        merged.append(pd.concat([ref, local], ignore_index=True))
    sel, metrics = merged
    assert set(sel.method) == set(roots) and len(sel) == len(roots)
    assert len(metrics)==4*len(roots) and set(metrics.method) == set(roots)
    for _, group in metrics.groupby("method"):
        assert set(zip(group.period,group.world)) == {(p,w) for p in ("early","late") for w in ("raw","refit")}
    verify(sel, metrics, roots)
    return roots, sel, metrics


def report(source, out):
    scores, rules, geometry = [], [], []
    for seed in range(10,15):
        roots, sel, metrics = load_comparison(seed,source,out,("rescaled","reoptimized"))
        new = out/f"s{seed}"
        geom = pd.read_csv(new/"geometry.csv").set_index("method")
        with np.load(new/"occupancy.npz") as f:
            matrices = f["matrices"]
        for method, root in roots.items():
            with np.load(root/"direction.npz") as f:
                theta = f["coefficient"]
                predicted = f["predicted_gain"].min()
                if method == "reoptimized":
                    np.testing.assert_allclose(predicted, f["dual_bound"], rtol=2e-7, atol=2e-7)
            rms = np.sqrt(np.maximum(0, [theta @ m @ theta for m in matrices]))
            g = geom.loc[method]
            np.testing.assert_allclose([*rms, predicted],[g.raw_rms,g.refit_rms,g.predicted_saving_pct],atol=1e-9)
            if method != "reference":
                assert (rms**2+1e-6*np.square(theta).sum() <= .05**2+1e-10).all()
        scores.append(metrics)
        rules.append(sel)
        geometry.append(geom.reset_index())
    m = pd.concat(scores)
    v = m.groupby(["seed","method"]).passed.all().unstack()
    for control in ("reference","rescaled"):
        v[f"only_vs_{control}"] = v.reoptimized & ~v[control]
        v[f"{control}_only"] = v[control] & ~v.reoptimized
    for table, name in ((m,"metrics"),(pd.concat(rules),"selection"),(pd.concat(geometry),"geometry"),
                        (v.reset_index(),"verdict")):
        table.to_csv(out/f"{name}.csv",index=False)
    print(v)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    report(a.source,a.out)
