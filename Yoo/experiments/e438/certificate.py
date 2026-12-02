"""Certify infeasibility with nonnegative combinations of the original physical constraints."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

HERE = Path(__file__).resolve().parent
NAMES = ("air_pct", "nh_minutes", "do_minutes", "mean_nh4")
SCALE = np.array([.5, 15., 15., .05])
LIMIT = np.array([-.5, 0., 0., .05])


def physical(a):
    return np.stack((.25 * a[..., 0].sum(-1), 15 * (a[..., 1] > 4).sum(-1),
                     15 * (a[..., 2] > 2).sum(-1), a[..., 1].mean(-1)), axis=-1)


def deficit(paths, neutral):
    base = physical(neutral)
    difference = physical(paths) - base
    difference[..., 0] *= 100 / base[:, 0].mean()
    return ((difference - LIMIT) / (len(neutral) * SCALE)).swapaxes(0, 1)


def compute(root, seed, stage):
    folder = f"s{seed}"
    dest = root / "e438_robust_flow_allocation" / folder
    arrays, names = [], []
    for world in ("raw", "refit"):
        with np.load(dest / f"{stage}_{world}.npz") as after, np.load(
            root / "e416_four_flow_choices" / folder / f"{stage}_{world}.npz") as original, np.load(
            root / "e325_overnight" / folder / stage / world / "neutral.npz") as baseline:
            after_masks, days, members = after["masks"], after["day"], after["member"]
            paths = original["paths"][after_masks]
            neutral = np.stack([baseline[k] for k in ("air", "nh4", "max_do")], axis=-1)
            for src in (original, baseline):
                for idx in ("day", "member"):
                    np.testing.assert_array_equal(after[idx], src[idx])
            for key in ("day", "carry", "nh4", "water"):
                if key == "day":
                    data = deficit(paths[:, :, :95], neutral[:, :95])
                elif key == "carry":
                    data = deficit(paths, neutral)
                else:
                    data = deficit(np.concatenate((paths[:, :, :96], after[key]), axis=2),
                                   np.concatenate((neutral[:, :96], after[f"neutral_{key}"]), axis=1))
                arrays.append(data)
                names.extend((world, key, m) for m in NAMES)
    d = np.concatenate(arrays, axis=-1)
    n, k, width = d.shape
    constraints = np.column_stack((-d.reshape(n*k, width), np.eye(n).repeat(k, axis=0)))
    equality = np.r_[np.ones(width), np.zeros(n)][None, :]
    res = linprog(np.r_[np.zeros(width), -np.ones(n)], A_ub=constraints, b_ub=np.zeros(n*k),
                  A_eq=equality, b_eq=[1], bounds=[(0, 1)]*width + [(None, None)]*n, method="highs")
    assert res.success, res.message
    weights = np.maximum(res.x[:width], 0)
    weights /= weights.sum()
    # The validity of this bound for every possible assignment needs only this minimum and positive weights.
    lower = np.min(d @ weights, axis=1).sum()
    np.testing.assert_allclose(lower, -res.fun, atol=1e-7, rtol=0)
    # The primal relaxation assigns an explicit probability distribution to each route.
    matrix = d.reshape(n*k, width).T
    probabilities = np.column_stack((np.repeat(np.eye(n), k, axis=1), np.zeros(n)))
    primal = linprog(np.r_[np.zeros(n*k), 1.], A_ub=np.column_stack((matrix, -np.ones(width))),
                     b_ub=np.zeros(width), A_eq=probabilities, b_eq=np.ones(n),
                     bounds=[(0, 1)]*(n*k) + [(None, None)], method="highs")
    assert primal.success, primal.message
    prob = np.maximum(primal.x[:-1].reshape(n, k), 0)
    prob /= prob.sum(axis=1, keepdims=True)
    upper = (d * prob[:, :, None]).sum(axis=(0, 1)).max()
    np.testing.assert_allclose(upper, lower, atol=1e-7, rtol=0)
    mixed_routes = int(((prob > 1e-8).sum(axis=1) > 1).sum())
    np.savez_compressed(dest / f"{stage}_relaxation.npz", probability=prob, masks=after_masks,
                        day=days, member=members)
    # A separate one-hot formulation tests existence without the minimum-change objective.
    integral = milp(np.zeros(n*k), integrality=np.ones(n*k),
                    bounds=Bounds(0., 1.), constraints=[
                        LinearConstraint(probabilities[:, :-1], 1., 1.),
                        LinearConstraint(matrix, -np.inf, 0.)])
    assert integral.status in (0, 2), integral.message
    if integral.success:
        selected = np.rint(integral.x).reshape(n, k)
        np.testing.assert_array_equal(selected.sum(axis=1), np.ones(n))
        assert (d * selected[:, :, None]).sum(axis=(0, 1)).max() < 1e-7
    rows = [dict(seed=seed, stage=stage, world=w, endpoint=e, measure=m, weight=v, lower=lower,
                 relaxed_upper=upper, mixed_routes=mixed_routes, integer_feasible=integral.success)
            for (w, e, m), v in zip(names, weights) if v > 0]
    pd.DataFrame(rows).to_csv(dest / f"{stage}_certificate.csv", index=False)
    print(seed, stage, "lower bound", lower, "verified relaxed maximum", upper, "mixed routes", mixed_routes, "integer feasible", integral.success, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--stage", choices=("fit", "check"))
    args = p.parse_args()
    if args.seed is not None and args.stage:
        compute(args.root, args.seed, args.stage)
    elif args.seed is None and args.stage is None:
        parts = [pd.read_csv(args.root / "e438_robust_flow_allocation" / f"s{s}" / f"{t}_certificate.csv")
                 for s in range(10, 15) for t in ("fit", "check")]
        all_weights = pd.concat(parts)
        bounds = pd.read_csv(HERE / "bounds.csv").set_index(["seed", "stage"])
        limits = all_weights.groupby(["seed", "stage"]).lower.first()
        assert (limits[bounds.robust_feasible] <= 1e-7).all()
        pd.testing.assert_series_equal(all_weights.groupby(["seed", "stage"]).integer_feasible.first().sort_index(),
                                       bounds.robust_feasible.sort_index(), check_names=False)
        all_weights.to_csv(HERE / "certificates.csv", index=False)
    else:
        p.error("select both a seed and a stage, or aggregate all cases")
