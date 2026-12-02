"""Confirm identical first rules and all committed early physical actions."""
import numpy as np
from reobserve import METHODS, Controller, encode, fit, replay
from run_load import main

PROJECT = "e311_second_observation"


def validate(root, stage, seed):
    cell = root / PROJECT / f"s{seed}"
    parent = root / "e310_joint_inspection" / f"s{seed}"
    historical = stage in ("fit", "check")
    with np.load(cell / f"rules_{stage}.npz") as locked:
        first = locked["retain"][:, :-4]
        for method in METHODS:
            np.testing.assert_array_equal(first, locked[method][:, :-4])
        if historical:
            with np.load(parent / f"rules_{stage}.npz") as old:
                np.testing.assert_array_equal(first, old["joint_inspection"])
    anchor = np.repeat(first[:, 0].astype(int), 5)
    slot = (anchor - 1) // 3
    for world in ("raw", "refit"):
        with np.load(cell / stage / world / "retain.npz") as pre:
            ids = pre["code"]
            if historical:
                with np.load(parent / stage / world / "joint_inspection.npz") as old:
                    for key in old.files:
                        np.testing.assert_array_equal(pre[key], old[key])
            eligible = (anchor > 0) & (slot < 6) & ((ids == 0) | ((ids - 1)//3 == slot + 1))
            for method in METHODS:
                with np.load(cell / stage / world / (method + ".npz")) as archive:
                    code = archive["code"]
                    np.testing.assert_array_equal(code[~eligible], ids[~eligible])
                    assert ((code[eligible] == 0) | ((code[eligible] - 1)//3 == slot[eligible] + 1)).all()


if __name__ == "__main__":
    main(project=PROJECT, signals={m: m for m in METHODS}, planner=fit, validate=validate,
         controller=Controller, encode=encode, replay=replay)
