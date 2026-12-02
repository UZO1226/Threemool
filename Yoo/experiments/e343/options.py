"""Choose an entire 90-minute feedback policy on a matched plant prefix."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e341"))
import capacity

POLICIES = (("e332_bounded_cuts", "conditional"), ("e337_pulse_tracking", "joint"),
            ("e337_pulse_tracking", "water"), ("e337_pulse_tracking", "air"),
            ("e338_least_air", "strict"), ("e338_least_air", "tolerance"), ("e338_least_air", "minimum"))


def load_cell(root, seed, stage, world, archives):
    cell = Path(f"s{seed}") / stage / world
    with np.load(root / "e325_overnight" / cell / "neutral.npz") as base:
        day, member = base["day"], base["member"]
        neutral = np.stack([base[k] for k in ("air", "nh4", "max_do")], axis=-1)
    paths = []
    for source, arm in POLICIES:
        with np.load(root / source / cell / (arm + ".npz")) as data:
            np.testing.assert_array_equal(data["day"], day)
            np.testing.assert_array_equal(data["member"], member)
            if not paths:
                codes = data["code"]
            np.testing.assert_array_equal(data["code"], codes)
            path = np.stack([data[k] for k in ("air", "nh4", "max_do")], axis=-1)
        if paths:
            for row, code in enumerate(codes):
                end = 6 * ((code - 1) // 3) + 6 if code else 120
                np.testing.assert_array_equal(paths[0][row, :end], path[row, :end])
        for h, end in zip(("day", "total"), capacity.ENDS):
            actual = capacity.report.physical(path, end).mean(axis=0)
            base_values = capacity.report.physical(neutral, end).mean(axis=0)
            expected = archives[source.split("_")[0]].loc[(seed, stage, world, arm, h)]
            np.testing.assert_allclose(actual - base_values, expected[list(capacity.report.MEASURES)].values.astype(float),
                                       atol=1e-8, rtol=0)
        paths.append(path)
    stacked = np.stack(paths)
    return day, member, stacked, neutral, capacity.contributions(stacked, neutral)


def run(root):
    tables = ([], [], [], [])
    archives = {e: pd.read_csv(HERE.parent / e / "metrics.csv").set_index(
        ["seed","stage","world","arm","horizon"]) for e in ("e332","e337","e338")}
    for seed in range(10, 15):
        for stage in ("fit","check"):
            key = dict(seed=seed, stage=stage)
            cells = {w: load_cell(root, seed, stage, w, archives) for w in ("raw","refit")}
            for w in cells:
                capacity.evaluate({w: cells[w]}, "free", key, tables)
            for mode in ("paired_member","calendar"):
                capacity.evaluate(cells, mode, key, tables)
    bounds, witness, metrics, minima = map(pd.DataFrame, tables)
    witness["policy"] = [POLICIES[i][1] for i in witness.action]
    stages = bounds.groupby(["seed","stage","mode"]).agg(
        feasible=("feasible","all"), positive=("positive","all"), half=("half","all"), worst=("exact","min")).reset_index()
    stages.loc[~stages.feasible, "worst"] = np.nan
    ranked = stages.pivot(index=["seed","stage"], columns="mode", values="worst").fillna(-np.inf)
    assert (ranked.calendar <= ranked.paired_member + 1e-7).all()
    assert (ranked.paired_member <= ranked.free + 1e-7).all()
    for name, rows in (("bounds", bounds), ("witness", witness), ("metrics", metrics),
                       ("minima", minima), ("by_seed", stages)):
        rows.to_csv(HERE / f"{name}.csv", index=False)
    print(stages.groupby(["mode","seed"])[["positive","half"]].all().groupby("mode").sum())
    print(stages.groupby(["mode","stage"])[["positive","half"]].sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
