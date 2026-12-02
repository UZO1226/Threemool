"""Bound six whole feedback policies sharing the e324 first 90 minutes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e342"))
import midpoint_bound as binary

capacity = binary.capacity
RECOVERY = {
    "one_proposal": ("e350_ammonia_recovery", "repay"),
    "one_delivered": ("e352_delivered_ammonia_lead", "one_delivered"),
    "three_proposal": ("e352_delivered_ammonia_lead", "three_proposal"),
    "three_delivered": ("e352_delivered_ammonia_lead", "three_delivered"),
}
NAMES = ("continue", "release", *RECOVERY)


def load_cell(root, seed, stage, world, archive):
    day, member, binary_paths, neutral, _ = binary.load_cell(root, seed, stage, world)
    cell = Path(f"s{seed}") / stage / world
    with np.load(root / "e325_overnight" / cell / "interleaved.npz") as f:
        codes = f["code"]
    # All four recovery paths retain the full pulse. Binary paths share its first half.
    end = np.where(codes > 0, 6 * ((codes - 1) // 3) + 12, 120)
    prefix = np.arange(120) < end[:, None]
    paths = list(binary_paths)
    for name, (source, arm) in RECOVERY.items():
        with np.load(root / source / cell / (arm + ".npz")) as f:
            for key, expected in (("day", day), ("member", member), ("code", codes)):
                np.testing.assert_array_equal(f[key], expected)
            path = f["trace"]
        np.testing.assert_array_equal(path[prefix], paths[0][prefix])
        for horizon, stop in zip(("day", "total"), capacity.ENDS):
            values = capacity.report.physical(path, stop) - capacity.report.physical(neutral, stop)
            expected = archive.loc[(seed, stage, world, name, horizon)]
            np.testing.assert_allclose(values.mean(axis=0), expected, rtol=0, atol=1e-8)
        paths.append(path)
    paths = np.stack(paths)
    return day, member, paths, neutral, capacity.contributions(paths, neutral)


def run(root):
    archive = pd.read_csv(HERE.parent / "e352/metrics.csv").set_index(
        ["seed", "stage", "world", "arm", "horizon"])[list(capacity.report.MEASURES)]
    tables = ([], [], [], [])
    for seed in range(10, 15):
        for stage in ("fit", "check"):
            cells = {world: load_cell(root, seed, stage, world, archive) for world in ("raw", "refit")}
            key = dict(seed=seed, stage=stage)
            for mode in ("calendar", "paired_member"):
                capacity.evaluate(cells, mode, key, tables)
            for world in cells:
                capacity.evaluate({world: cells[world]}, "free", key, tables)
            print(seed, stage, "verified", flush=True)
    bounds, witnesses, metrics, minima = map(pd.DataFrame, tables)
    witnesses["policy"] = [NAMES[i] for i in witnesses.action]
    keys = ["seed", "stage", "mode", "worlds"]
    prior = pd.read_csv(HERE.parent / "e342/bounds.csv")
    pairs = bounds.merge(prior[keys + ["exact"]], on=keys, validate="one_to_one", suffixes=("", "_binary"))
    assert len(pairs) == len(bounds) == len(prior)
    assert (pairs.exact.fillna(-np.inf) + 1e-7 >= pairs.exact_binary.fillna(-np.inf)).all()
    stages = bounds.groupby(["seed", "stage", "mode"]).agg(
        feasible=("feasible", "all"), half=("half", "all"), positive=("positive", "all"),
        worst=("exact", "min")).reset_index()
    stages.loc[~stages.feasible, "worst"] = np.nan
    rank = stages.pivot(index=["seed", "stage"], columns="mode", values="worst").fillna(-np.inf)
    assert (rank.calendar <= rank.paired_member + 1e-7).all()
    assert (rank.paired_member <= rank.free + 1e-7).all()
    for name, frame in (("bounds", pairs), ("witness", witnesses), ("metrics", metrics),
                        ("minima", minima), ("by_seed", stages)):
        frame.to_csv(HERE / (name + ".csv"), index=False)
    print(stages.groupby(["mode", "stage"]).half.sum())
    print(stages.groupby(["mode", "seed"]).half.all().groupby("mode").sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
