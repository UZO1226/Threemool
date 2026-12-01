"""Decompose the observed cumulative controller's paired water changes on frozen trajectories."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from summary import OBSERVER_SHA, STAGES, WORLDS, check_decisions, daily, load_file, save_complete


def terms(physical, estimated, baseline, threshold):
    # Convert each physical observation exactly as in the policy, before applying the indicator.
    observed = physical.astype(np.float32)
    def cost(x):
        return x.astype(float) if threshold is None else (x > threshold).astype(float)
    x, m, e, b = (cost(v) for v in (physical, observed, estimated, baseline))
    values = np.stack((m-e, e-b, x-m, x-b))
    np.testing.assert_allclose(values[:3].sum(axis=0), values[3], rtol=0, atol=1e-12)
    # One row is one date and one model member, each with 95 next observations.
    return values.mean(axis=2).mean(axis=1) if threshold is None else 15 * values.sum(axis=2).mean(axis=1)


def cell(results, seed, stage, world):
    rel = Path(f"s{seed}") / stage / world
    dev = stage in ("early", "late")
    n = 200 if dev else 60
    actual = load_file(results / "e283_water_feedback" / rel / "cumulative.npz", n)
    assert actual["observer_sha"].item() == OBSERVER_SHA
    base = load_file(results / "e281_flow_memory" / rel / "baseline.npz", n)
    for key in ("day", "member"):
        np.testing.assert_array_equal(actual[key], base[key])
    check_decisions(actual, "cumulative")
    dates = np.unique(actual["day"])
    if dev:
        start = "2021-09-11" if stage == "early" else "2021-10-21"
        dates = pd.date_range(start, periods=20).strftime("%Y-%m-%d").to_numpy()
    selected = np.isin(actual["day"], dates)
    assert selected.sum() == 5*len(dates) and len(dates) == (20 if dev else 12)
    measured = (daily(actual, dates) - daily(base, dates)).mean()
    rows = []
    for metric, key, estimate, threshold, limit in (
        ("nh", "nh4", "estimated_nh4", 4., 0.),
        ("do", "max_do", "estimated_do", 2., 0.),
        ("mean_nh4", "nh4", "estimated_nh4", None, .05),
    ):
        online, error, rounding, paired = terms(actual[key][selected], actual[estimate][selected],
                                                base[key][selected], threshold)
        np.testing.assert_allclose(paired, measured[metric], rtol=0, atol=1e-11)
        rows.append(dict(seed=seed, stage=stage, world=world, metric=metric,
                         days=len(dates), online_difference=online, reference_error=error,
                         observation_rounding=rounding, paired_difference=paired,
                         online_within_limit=online <= limit, paired_within_limit=paired <= limit))
    return rows


def toy():
    just_above = np.nextafter(4., np.inf)
    actual = np.array([[4., 5., just_above]])
    estimated = np.array([[4.125, 5., 4.]], dtype=np.float32)
    baseline = np.array([[4., 5., 4.]])
    np.testing.assert_array_equal(terms(actual, estimated, baseline, 4.), [-15., 15., 15., 15.])
    x = np.array([[2., 3.]])
    np.testing.assert_array_equal(terms(x, x-.5, x-.25, None), [.5, -.25, 0., .25])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--available", action="store_true", help="report only already-published paired paths")
    args = parser.parse_args()
    toy()
    rows = []
    for seed in range(10,15):
        for stage in STAGES:
            for world in WORLDS:
                rel = Path(f"s{seed}") / stage / world
                if args.available and not all(p.is_file() for p in (
                    args.results / "e283_water_feedback" / rel / "cumulative.npz",
                    args.results / "e281_flow_memory" / rel / "baseline.npz",
                )):
                    continue
                rows.extend(cell(args.results, seed, stage, world))
    table = pd.DataFrame(rows)
    assert len(table) and (args.available or len(table) == 120)
    save_complete(table, args.output)
    print(len(table)//3, "paired policy/period/plant conditions", flush=True)
