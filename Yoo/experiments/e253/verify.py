"""Independently check held-out decisions, effects and unique pairs from branch endpoints."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd


def verify(source, archive, out):
    by = ["day", "member", "t"]
    gate = pd.read_csv(archive / "decisions.csv").query("policy == 'z'")
    metrics = pd.read_csv(out / "metrics.csv")
    chosen = pd.read_csv(out / "candidates.csv").query("support").sort_values(
        ["gain", "saving", "candidate"], ascending=[False, False, True])
    assert not chosen.operational.any()
    rule = chosen.iloc[0]
    assert (rule.feature, rule.side) == ("nh4", "le")
    checked = []
    for row in metrics.itertuples():
        prefix, seed, model = row.prefix, row.seed, row.model
        old = gate.query("prefix==@prefix and seed==@seed and model==@model").set_index(by)
        branches = pd.read_csv(source / f"{prefix}_{seed}_{model}.csv", float_precision="round_trip")
        def endpoint(name):
            return branches.loc[branches.arm.eq(name)].set_index(by).loc[old.index]
        fields = ["air", "nh_minutes", "do_minutes"]
        delta = endpoint("down")[fields] - endpoint("base")[fields]
        with np.load(archive / f"{prefix}_{seed}_{model}.npz") as f:
            index = pd.MultiIndex.from_arrays([f[k] for k in by], names=by)
            nh = pd.Series(f["obs"][:, 0], index=index).loc[old.index]
        add = ~old.chosen & (nh <= rule.threshold)
        assert len(delta) == row.n == 100 and add.sum() == row.added
        positive = (delta.air <= -1) & (delta.nh_minutes <= 0) & (delta.do_minutes <= 0)
        for name, mask in (("added", add), ("combined", add | old.chosen), ("base", old.chosen)):
            for field in fields:
                value = delta.loc[mask, field].sum()/len(delta)
                np.testing.assert_allclose(value, getattr(row, name+"_"+field), atol=1e-9)
        checked.append(pd.DataFrame(dict(local=positive, add=add, old=old.chosen, prefix=prefix,
                                         seed=seed, model=model)).reset_index())
    all_rows = pd.concat(checked, ignore_index=True)
    pair_id = ["prefix", "seed", *by]
    all_rows["success"] = all_rows.groupby(pair_id).local.transform("all")
    for (prefix, seed, model), f in all_rows.groupby(["prefix", "seed", "model"]):
        r = metrics.query("prefix==@prefix and seed==@seed and model==@model").iloc[0]
        hits = f.success & f["add"]
        missed = f.success & ~f.old
        assert (r.hits, r.hit_days, r.missed) == (hits.sum(), f.loc[hits, "day"].nunique(), missed.sum())
        np.testing.assert_allclose(r.random_hits, missed.sum() * f["add"].sum() / (~f.old).sum())
    summary = pd.read_csv(out / "paired.csv").set_index("prefix")
    for prefix, f in all_rows.groupby("prefix"):
        p = f.groupby(pair_id)
        assert p.size().eq(2).all()
        y = p.local.all()
        np.testing.assert_array_equal(summary.loc[prefix], [y.sum(), (y & ~p.old.any()).sum(), (y & p["add"].all()).sum()])
    print("Verified 2,000 decisions, 1,000 paired outcomes and both recovery counts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "archive", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    verify(args.source, args.archive, args.out)
