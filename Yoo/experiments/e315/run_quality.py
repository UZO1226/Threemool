"""Validate both assignments, common opening state and reproduction of the pooled controller."""
import numpy as np
from quality_route import Controller, METHODS, encode, fit, inputs, replay
from run_load import main

PROJECT = "e315_opening_quality"


def validate(root, stage, seed):
    cell = root / PROJECT / f"s{seed}"
    parent = root / "e310_joint_inspection" / f"s{seed}"
    historical = stage in ("fit", "check")
    with np.load(cell / f"rules_{stage}.npz") as locked:
        np.testing.assert_array_equal(locked["quality"], locked["swapped"])
        np.testing.assert_array_equal(locked["pooled"][:, 1:16], locked["pooled"][:, 16:])
        if historical:
            with np.load(parent / f"rules_{stage}.npz") as known:
                np.testing.assert_array_equal(locked["pooled"][:, 1:16], known["joint_inspection"])
    for method in METHODS:
        with np.load(cell / stage / "raw" / (method + ".npz")) as raw, np.load(cell / stage / "refit" / (method + ".npz")) as refit:
            for k in ("code", "readings"):
                np.testing.assert_array_equal(raw[k], refit[k])
    if historical:
        for world in ("raw", "refit"):
            with np.load(cell / stage / world / "pooled.npz") as measured, np.load(parent / stage / world / "joint_inspection.npz") as old:
                for k in old.files:
                    v = measured[k][:, :, :2] if k == "readings" else measured[k]
                    np.testing.assert_array_equal(v, old[k])


if __name__ == "__main__":
    main(project=PROJECT, signals={m: m for m in METHODS}, planner=fit, validate=validate,
         controller=Controller, encode=encode, replay=replay, read_inputs=inputs)
