"""Compare attainable water-quality sets of frozen whole-episode policy mixtures."""
import argparse
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

TOL = 1e-7
ARMS = ("actor", "selector", "high_cut")
VALUES = {"actor": (800, 900, 1000, 1100, 1250),
          "selector": (-500, -125, 0, 125, 500), "high_cut": (-500, -125, 0, 125, 500)}


def slice_weights(points, target):
    """Extreme feasible weights with constraints sum=1 and executed air=target."""
    basis = np.eye(len(points))
    air = points[:, 0]
    weights = [basis[i] for i in range(len(air)) if abs(air[i] - target) <= 1e-9]
    for i, j in combinations(range(len(air)), 2):
        if min(air[i], air[j]) < target < max(air[i], air[j]):
            t = (target - air[i]) / (air[j] - air[i])
            weights.append((1 - t) * basis[i] + t * basis[j])
    return np.array(weights).reshape(-1, len(points))


def best_at_cap(points, target, cap):
    constraints = np.stack([np.ones(len(points)), (points[:, 0] - target) / 1000])
    opt = linprog(points[:, 1], A_eq=constraints, b_eq=[1, 0],
                  A_ub=points[:, 2][None, :], b_ub=[cap], bounds=(0, None),
                  method="highs", options={"primal_feasibility_tolerance": 1e-10,
                                          "dual_feasibility_tolerance": 1e-10})
    if opt.status == 2:
        return None
    if not opt.success:
        raise RuntimeError(opt.message)
    w = opt.x
    air, _, do = w @ points
    assert min(w) >= -1e-9 and abs(w.sum() - 1) < 1e-9
    assert abs(air - target) < 1e-6 and do <= cap + TOL
    return w


def encode(w):
    return ",".join(format(float(x), ".17g") for x in w)


def compare(c, r, target):
    ref = slice_weights(r, target)
    cand = slice_weights(c, target)
    assert len(ref) and len(cand)
    ref_values = ref @ r
    axis_delta = (cand @ c).min(axis=0) - ref_values.min(axis=0)
    witnesses = []
    for rw, (_, rn, rd) in zip(ref, ref_values):
        cw = best_at_cap(c, target, rd)
        row = dict(ref_weights=encode(rw), ref_nh=rn, ref_do=rd, feasible=cw is not None,
                   cand_weights="", cand_nh=np.nan, cand_do=np.nan, joint=False)
        if cw is not None:
            _, cn, cd = cw @ c
            row.update(cand_weights=encode(cw), cand_nh=cn, cand_do=cd,
                       joint=bool(cn < rn - TOL and cd <= rd + TOL))
        witnesses.append(row)
    return dict(joint=all(x["joint"] for x in witnesses),
                separate=bool(axis_delta[1] < -TOL and axis_delta[2] <= TOL),
                nh_min_delta=axis_delta[1], do_min_delta=axis_delta[2]), witnesses


def inputs(root, model, prefix, seed):
    arms = {}
    day_tags = None
    for arm in (*ARMS, "park") if model == "raw" else ARMS:
        rows = []
        for setting in VALUES.get(arm, (0,)):
            folder = f"p{prefix}_s{seed}"
            if arm == "park":
                path = root.parent / "e193" / folder / "shield_selector.npz"
                nh, do = "nh", "do"
            else:
                path = root / model / folder / f"{arm}_{setting}.npz"
                nh, do = "nh4", "max_do"
            with np.load(path) as z:
                days, members = z["day"], z["member"]
                assert list(days[::5]) == sorted(set(days)) and len(set(days)) == 40
                np.testing.assert_array_equal(days, np.repeat(days[::5], 5))
                np.testing.assert_array_equal(members, np.tile(range(5), 40))
                if day_tags is None:
                    day_tags = days.copy()
                np.testing.assert_array_equal(days, day_tags)
                air, n, d = z["air"], z[nh], z[do]
                assert air.shape == n.shape == d.shape == (200, 95)
                assert all(np.isfinite(arr).all() for arr in (air, n, d))
                rows.append([air.sum(1).mean() / 4, 15 * (n > 4).sum(1).mean(),
                             15 * (d > 2).sum(1).mean()])
        arms[arm] = np.array(rows)
    return arms


def analyze(root, output):
    details, budgets, seeds = [], [], []
    original = pd.read_csv(root / "points.csv").set_index(["model", "prefix", "seed", "arm", "value"]).sort_index()
    for model in ("raw", "refit"):
        for prefix in (108, 148):
            for seed in range(10, 15):
                arms = inputs(root, model, prefix, seed)
                for arm in ARMS:
                    known = original.loc[(model, prefix, seed, arm), ["air", "nh", "do"]]
                    np.testing.assert_array_equal(known.index, VALUES[arm])
                    np.testing.assert_allclose(arms[arm], known.values, rtol=0, atol=1e-8)
                for candidate, reference in permutations(arms, 2):
                    c, r = arms[candidate], arms[reference]
                    low = max(min(c[:, 0]), min(r[:, 0]))
                    high = min(max(c[:, 0]), max(r[:, 0]))
                    keys = dict(model=model, prefix=prefix, seed=seed, candidate=candidate, reference=reference)
                    anchor = "park" in (candidate, reference)
                    eligible = high >= low if anchor else high - low >= 3000
                    passes = []
                    projections = []
                    if eligible:
                        for fraction in ((0.,) if anchor else (.25, .5, .75)):
                            target = low + fraction * (high - low)
                            info, rows = compare(c, r, target)
                            loc = dict(**keys, fraction=fraction, air=target)
                            budgets.append(dict(**loc, **info))
                            details.extend(dict(**loc, **row) for row in rows)
                            passes.append(info["joint"])
                            projections.append(info["separate"])
                    seeds.append(dict(**keys, eligible=eligible, overlap_m3=max(0., high-low),
                                      joint=all(passes) if eligible else None,
                                      separate=all(projections) if eligible else None))
    df = pd.DataFrame(seeds)
    decisions = []
    paired = df[(df.candidate != "park") & (df.reference != "park")]
    for (c, r, p), g in paired.groupby(["candidate", "reference", "prefix"]):
        yes = no = projected = eligible = 0
        for _, each in g.groupby("seed"):
            assert set(each.model) == {"raw", "refit"} and len(each) == 2
            known = each[each.eligible]
            eligible += len(known) == 2
            yes += len(known) == 2 and known.joint.all()
            projected += len(known) == 2 and known.separate.all()
            no += bool((known.joint == False).any())
        upper = 5 - no
        verdict = "support" if yes >= 4 else "reject" if upper <= 2 else "below" if upper == 3 else "insufficient"
        decisions.append(dict(candidate=c, reference=r, prefix=p, comparable=eligible,
                              joint=yes, separate=projected, upper=upper, verdict=verdict))
    for name, rows in (("witnesses", details), ("budgets", budgets), ("seeds", seeds), ("decisions", decisions)):
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("e199", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.e199, args.output)
