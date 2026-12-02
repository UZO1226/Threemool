"""Certify failure directly from per-episode lower bounds on each water violation."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from recovery_options import HERE, capacity, load_cell


def run(root):
    archive = pd.read_csv(HERE.parent / "e352/metrics.csv").set_index(
        ["seed", "stage", "world", "arm", "horizon"])[list(capacity.report.MEASURES)]
    facts = []
    feasible = []
    witness = pd.read_csv(HERE.parent / "e342/witness.csv").query("mode=='calendar'")
    shared = witness.groupby(["seed", "stage", "day"]).action.nunique()
    assert shared.eq(1).all()
    for seed in range(10, 15):
        for stage in ("fit", "check"):
            for world in ("raw", "refit"):
                day, member, paths, neutral, _ = load_cell(root, seed, stage, world, archive)
                selected = witness.query("seed==@seed and stage==@stage and world==@world")
                if len(selected):
                    np.testing.assert_array_equal(selected.day, day)
                    np.testing.assert_array_equal(selected.member, member)
                    assert selected.groupby("day").action.nunique().eq(1).all()
                for stop in (95, 120):
                    row = dict(seed=seed, stage=stage, world=world, stop=stop)
                    for sensor, threshold, name in ((1, 4, "nh"), (2, 2, "do")):
                        counts = (paths[:, :, :stop, sensor] > threshold).sum(axis=2)
                        original = (neutral[:, :stop, sensor] > threshold).sum(axis=1)
                        row[name] = 15 * (counts.min(axis=0) - original).mean()
                    facts.append(row)
                    if len(selected):
                        actual = paths[selected.action.to_numpy(), np.arange(len(day))]
                        costs = capacity.report.physical(actual, stop)
                        base = capacity.report.physical(neutral, stop)
                        delta = (costs - base).mean(axis=0)
                        safe = (delta[1:] <= [0, 0, .05]).all()
                        saving = -100 * delta[0] / base[:, 0].mean()
                        feasible.append(dict(seed=seed, stage=stage, world=world, stop=stop,
                                             safe=safe, saving_pct=saving, half=safe and saving>=.5))
    frame = pd.DataFrame(facts)
    frame.to_csv(HERE / "water_lower_bounds.csv", index=False)
    upper = frame.groupby("seed")[["nh", "do"]].max().le(0).all(axis=1)
    existing = pd.DataFrame(feasible)
    existing.to_csv(HERE / "binary_witness_recheck.csv", index=False)
    evidence = existing.groupby("seed").half.agg(["all", "size"]).reindex(upper.index)
    lower = evidence["all"].eq(True) & evidence["size"].eq(8)
    print(pd.DataFrame(dict(existing_feasible=lower, possible_by_water=upper)))
    assert (lower <= upper).all()


if __name__ == "__main__":
    run(Path(sys.argv[1]))
