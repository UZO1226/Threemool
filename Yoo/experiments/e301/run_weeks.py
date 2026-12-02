"""Operate each weekly stress rule and verify exact reproduction of the historical nominal control."""
import numpy as np
from week_tree import METHODS, plans
from run_tree import main

PROJECT = "e301_week_stress"


def compare_nominal(root, seed, stage):
    if stage not in ("fit", "check"):
        return
    source = root / "e299_period_tree" / f"s{seed}"
    current = root / PROJECT / f"s{seed}"
    with np.load(source / f"plans_{stage}.npz") as previous, np.load(current / f"plans_{stage}.npz") as now:
        for col in ("day", "training_days", "opening", "feasibility", "excluded_week"):
            np.testing.assert_array_equal(previous[col], now[col])
        for suffix in ("", "_rule"):
            np.testing.assert_array_equal(previous["period_fcsrl" + suffix], now["nominal" + suffix])
    for world in ("raw", "refit"):
        with (np.load(source / stage / world / "period_fcsrl.npz") as old,
              np.load(current / stage / world / "nominal.npz") as new):
            assert set(old.files) == set(new.files)
            for key in old.files:
                np.testing.assert_array_equal(old[key], new[key])


if __name__ == "__main__":
    main(PROJECT, METHODS, plans, compare_nominal)
