"""Reconstruct the original, uniformly rescaled, and reoptimized deterministic comparisons."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from e272.report import read_scores, verify


def load_comparison(seed, source, out, arms):
    old, new = source/f"s{seed}", out/f"s{seed}"
    roots = {"reference": old/"full", **{name: new/name for name in arms}}
    original = pd.read_csv(old/"selection.csv").query('method=="full"').assign(method="reference")
    assert len(original)==1
    alpha = original.scale.item()
    root = roots["reference"]
    with np.load(root/"direction.npz") as direction, np.load(root/"head.npz") as deployed:
        np.testing.assert_array_equal(deployed["coordinates"],alpha*direction["coefficient"])
    # The applied reference head and its four matched rollouts are sufficient even when
    # another method from the source experiment has yet to finish its evaluation.
    rows = []
    for period in ("early","late"):
        for world in ("raw","refit"):
            base = read_scores(root,period,world,[0.,0.,0.])
            changed = read_scores(root,period,world,[alpha,0.,0.])
            diff = (changed-base).mean()
            saving = -100*diff.air/base.air.mean()
            rows.append(dict(seed=seed,method="reference",period=period,world=world,
                             air=diff.air,nh=diff.nh,do=diff.do,saving_pct=saving,
                             passed=saving>=.5 and max(diff.nh,diff.do)<=1e-7))
    ref = pd.DataFrame(rows)
    if (old/"metrics.csv").exists():
        recorded = pd.read_csv(old/"metrics.csv").query('method=="full"').assign(method="reference")
        keys = ["seed","method","period","world"]
        pd.testing.assert_frame_equal(ref.set_index(keys).sort_index(),recorded.set_index(keys).sort_index(),
                                      check_exact=False,rtol=0,atol=1e-7)
    sel = pd.concat([original,pd.read_csv(new/"selection.csv")],ignore_index=True)
    metrics = pd.concat([ref,pd.read_csv(new/"metrics.csv")],ignore_index=True)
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
