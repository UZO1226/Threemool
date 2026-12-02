"""Validate two clock actions and reproduce the frozen first assignment comparison."""
import numpy as np
from joint_wait import Controller, SIGNALS, encode, fit, replay
from run_load import main

PROJECT = "e313_joint_wait"


def validate(root, stage, seed):
    cell = root / PROJECT / f"s{seed}"
    previous = root / "e311_second_observation" / f"s{seed}"
    historical = stage in ("fit", "check")
    with np.load(cell / f"rules_{stage}.npz") as locked:
        base = locked["fixed_first"]
        # Fixed clock (11 coefficients) and original first split feature and threshold.
        for method in SIGNALS:
            np.testing.assert_array_equal(base[:, :13], locked[method][:, :13])
        if historical:
            with np.load(previous / f"rules_{stage}.npz") as old:
                np.testing.assert_array_equal(base, old["new_reading"])
    clock = (np.repeat(base[:, 0].astype(int), 5) - 1) // 3
    for world in ("raw", "refit"):
        for method in SIGNALS:
            with np.load(cell / stage / world / (method + ".npz")) as trace:
                ids = trace["code"]
                slot = (ids - 1) // 3
                assert ((ids == 0) | ((clock >= 0) & ((slot == clock) | (slot == clock + 1)))).all()
                if method == "fixed_first" and historical:
                    with np.load(previous / stage / world / "new_reading.npz") as old:
                        for key in old.files:
                            np.testing.assert_array_equal(trace[key], old[key])


if __name__ == "__main__":
    main(project=PROJECT, signals=SIGNALS, planner=fit, validate=validate,
         controller=Controller, encode=encode, replay=replay)
