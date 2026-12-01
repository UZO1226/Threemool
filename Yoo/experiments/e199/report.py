"""Compare monotone operating curves only within their common delivered-air range."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TOL = 1e-7
ARMS = ("actor", "selector", "high_cut")
PAIRS = (("selector", "actor"), ("high_cut", "actor"), ("high_cut", "selector"))


def metrics(path, shield=False):
    with np.load(path) as data:
        air = data["air"]
        nh = data["nh" if shield else "nh4"]
        do = data["do" if shield else "max_do"]
        assert air.shape == nh.shape == do.shape == (200, 95)
        assert all(np.isfinite(arr).all() for arr in (air, nh, do))
        assert np.array_equal(data["member"], np.tile(range(5), 40))
        assert len(np.unique(data["day"])) == 40
        nh_min = 15 * (nh > 4).sum(1).mean()
        do_min = 15 * (do > 2).sum(1).mean()
        return dict(air=air.sum(1).mean() / 4, nh=nh_min, do=do_min, cost=(nh_min + do_min) / 15)


def monotone(frame, arm):
    diffs = np.diff(frame.air.to_numpy())
    return bool(np.all(diffs > TOL)) if arm == "actor" else bool(np.all(diffs < -TOL))


def interpolate(sorted_frame, targets):
    return np.stack([np.interp(targets, sorted_frame.air, sorted_frame[metric])
                     for metric in ("nh", "do")], axis=-1)


def summarize(root, output):
    points, comparisons, estimates, anchors = [], [], [], []
    for model in ("raw", "refit"):
        for prefix in (108, 148):
            for seed in range(10, 15):
                keys = dict(model=model, prefix=prefix, seed=seed)
                folder = root / model / f"p{prefix}_s{seed}"
                curves = {}
                for arm in ARMS:
                    values = (800, 900, 1000, 1100, 1250) if arm == "actor" else (-500, -125, 0, 125, 500)
                    data = [dict(value=v, **metrics(folder / f"{arm}_{v}.npz")) for v in values]
                    curve = pd.DataFrame(data)
                    increasing = monotone(curve, arm)
                    points.extend(dict(**keys, arm=arm, monotone=increasing, **row) for row in data)
                    curves[arm] = (increasing, curve)
                    if model == "raw" and arm != "actor":
                        baseline = metrics(root.parent / f"e193/{folder.name}/shield_selector.npz", True)
                        covered = curve.air.min() <= baseline["air"] <= curve.air.max()
                        entry = dict(**keys, arm=arm, air=baseline["air"], eligible=increasing and covered,
                                     delta_nh=np.nan, delta_do=np.nan, joint=None)
                        if entry["eligible"]:
                            delta = interpolate(curve.sort_values("air"), baseline["air"]) - [baseline["nh"], baseline["do"]]
                            entry.update(delta_nh=delta[0], delta_do=delta[1],
                                         joint=delta[0] < -TOL and delta[1] <= TOL)
                        anchors.append(entry)
                for candidate, reference in PAIRS:
                    cm, c = curves[candidate]
                    rm, r = curves[reference]
                    lo = max(c.air.min(), r.air.min())
                    hi = min(c.air.max(), r.air.max())
                    eligible = cm and rm and hi - lo >= 3000
                    cn, rn = c.iloc[2], r.iloc[2]
                    da, dn, dd = cn.air - rn.air, cn.nh - rn.nh, cn.do - rn.do
                    ids = dict(**keys, candidate=candidate, reference=reference)
                    row = dict(**ids, candidate_monotone=cm, reference_monotone=rm,
                               overlap_width=max(0., hi-lo), eligible=eligible,
                               native_air_delta=da, native_nh_delta=dn, native_do_delta=dd,
                               native_three=da < -TOL and dn < -TOL and dd <= TOL,
                               native_cost_within=cn.cost <= 12 + TOL, joint=None, both_strict=None)
                    if eligible:
                        fractions = np.array([.25, .5, .75])
                        targets = lo + (hi-lo) * fractions
                        diff = interpolate(c.sort_values("air"), targets) - interpolate(r.sort_values("air"), targets)
                        row["joint"] = bool(np.all(diff[:, 0] < -TOL) and np.all(diff[:, 1] <= TOL))
                        row["both_strict"] = bool(np.all(diff < -TOL))
                        for f, target, (nh, do) in zip(fractions, targets, diff):
                            estimates.append(dict(**ids, fraction=f, air=target, delta_nh=nh, delta_do=do))
                    comparisons.append(row)
    for name, rows in (("points", points), ("comparisons", comparisons), ("matched", estimates), ("park_anchor", anchors)):
        frame = pd.DataFrame(rows)
        if name == "matched" and frame.empty:
            frame = pd.DataFrame(columns=["model", "prefix", "seed", "candidate", "reference",
                                          "fraction", "air", "delta_nh", "delta_do"])
        frame.to_csv(output / (name + ".csv"), index=False)
    df = pd.DataFrame(comparisons)
    decisions = []
    for (candidate, reference, prefix), group in df.groupby(["candidate", "reference", "prefix"]):
        successes = failures = comparable = 0
        for _, seed_group in group.groupby("seed"):
            assert len(seed_group) == 2
            known = seed_group.loc[seed_group.eligible, "joint"]
            comparable += len(known) == 2
            successes += len(known) == 2 and known.all()
            failures += bool((known == False).any())
        verdict = "supported" if successes >= 4 else "below" if failures >= 2 else "insufficient"
        decisions.append(dict(candidate=candidate, reference=reference, prefix=prefix,
                              both_models_comparable=comparable, both_models_pass=successes,
                              observed_failure=failures, upper_possible=5-failures, verdict=verdict))
    decision = pd.DataFrame(decisions)
    decision.to_csv(output / "decisions.csv", index=False)
    print(decision.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summarize(args.root, args.output)
