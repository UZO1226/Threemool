"""Audit independent full-data and leave-one-week inspection policies."""
import numpy as np
from voting import METHODS, Committee, encode, fit, replay
from run_load import main

PROJECT = "e314_temporal_votes"


def validate(root, stage, seed):
    cell = root / PROJECT / f"s{seed}"
    parent = root / "e310_joint_inspection" / f"s{seed}"
    with np.load(cell / f"rules_{stage}.npz") as locked:
        shape = locked["all_days"].shape
        count = 11 if stage == "fit" else 12
        members = locked["cumulative"].reshape(shape[0], count, shape[1])
        np.testing.assert_array_equal(locked["cumulative"], locked["same_clock"])
        assert ((members == locked["representative"][:, None]).all(axis=2)).any(axis=1).all()
        if stage in ("fit", "check"):
            with np.load(parent / f"rules_{stage}.npz") as old:
                np.testing.assert_array_equal(locked["all_days"], old["joint_inspection"])
        if stage == "check":
            with np.load(parent / "rules_fit.npz") as held:
                for group in members:
                    np.testing.assert_array_equal(group, held["joint_inspection"])
    for world in ("raw", "refit"):
        folder = cell / stage / world
        with np.load(folder / "same_clock.npz") as same, np.load(folder / "cumulative.npz") as cum:
            strict = same["code"] > 0
            assert (cum["code"][strict] > 0).all()
            assert (((cum["code"][strict]-1)//3) <= ((same["code"][strict]-1)//3)).all()
        if stage in ("fit", "check"):
            with np.load(folder / "all_days.npz") as total, np.load(parent / stage / world / "joint_inspection.npz") as old:
                for key in old.files:
                    np.testing.assert_array_equal(total[key], old[key])


if __name__ == "__main__":
    main(project=PROJECT, signals={m: m for m in METHODS}, planner=fit, validate=validate,
         controller=Committee, encode=encode, replay=replay)
