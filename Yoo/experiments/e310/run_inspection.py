"""Verify fixed-control reproduction and the time of every active physical decision."""
import numpy as np
from inspection import METHODS, TriggerResponse, encode, fit, replay
from run_load import main

PROJECT = "e310_joint_inspection"


def validate(root, stage, seed):
    cell = root / PROJECT / f"s{seed}"
    parent = root / "e302_load_crossing" / f"s{seed}"
    with np.load(cell / f"rules_{stage}.npz") as rules:
        fixed = rules["fixed"][:, 0].astype(int)
        np.testing.assert_array_equal(rules["sequential"][:, 0], fixed)
        historical = stage in ("fit", "check")
        if historical:
            with np.load(parent / f"rules_{stage}.npz") as original:
                np.testing.assert_array_equal(rules["fixed"][:, :11], original["fixed"])
        for method in METHODS:
            anchor = np.repeat(rules[method][:, 0].astype(int), 5)
            assert ((0 <= anchor) & (anchor <= 21)).all()
            slot = (anchor - 1) // 3
            for world in ("raw", "refit"):
                with np.load(cell / stage / world / (method + ".npz")) as trace:
                    code = trace["code"]
                    when = (code - 1) // 3
                    allowed = (when == slot) | ((slot >= 1) & (slot <= 5) & (when == slot + 1))
                    assert ((code == 0) | ((anchor > 0) & allowed)).all()
                    if method == "joint_cancel":
                        assert ((code == 0) | (code == anchor)).all()
                    if method == "fixed" and historical:
                        with np.load(parent / stage / world / "fixed.npz") as original:
                            for key in original.files:
                                np.testing.assert_array_equal(trace[key], original[key])


if __name__ == "__main__":
    main(project=PROJECT, signals={m: m for m in METHODS}, planner=fit, validate=validate,
         controller=TriggerResponse, encode=encode, replay=replay)
