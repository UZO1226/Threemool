"""Operate and check the common upstream trigger in both simulated plants."""
import numpy as np
from week_response import METHODS, TriggerResponse, encode, fit, replay, verify_stream
from load_rule import Rule
from run_load import main

PROJECT = "e307_week_response"


def validate(root, stage, seed):
    cell = root / PROJECT / f"s{seed}"
    historical = stage in ("fit", "check")
    parent = root / "e306_trigger_response" / f"s{seed}"
    with np.load(cell / f"rules_{stage}.npz") as locked:
        base = locked["same_sample"][:, :11]
        for m in METHODS:
            np.testing.assert_array_equal(locked[m][:, :11], base)
        if historical:
            with np.load(parent / f"rules_{stage}.npz") as old:
                np.testing.assert_array_equal(locked["same_sample"], old["full_response"])
    anchors = [Rule(int(r[0]), int(r[1]), bool(r[2]), int(r[3]), tuple(r[4:])) for r in base]
    for world in ("raw", "refit"):
        for method in METHODS:
            with np.load(cell / stage / world / (method + ".npz")) as trace:
                code = trace["code"]
                original = verify_stream(anchors, "load", trace["readings"])
                slot = (original - 1) // 3
                chosen = (code - 1) // 3
                delayed = (slot >= 1) & (slot <= 5) & (chosen == slot + 1)
                assert ((code == 0) | ((original > 0) & ((slot == chosen) | delayed))).all()
                if method == "crossfit_cancel":
                    assert ((code == 0) | (code == original)).all()
                if historical and method == "same_sample":
                    with np.load(parent / stage / world / "full_response.npz") as old:
                        for key in old.files:
                            np.testing.assert_array_equal(trace[key], old[key])


if __name__ == "__main__":
    main(project=PROJECT, signals={m: m for m in METHODS}, planner=fit, validate=validate,
         controller=TriggerResponse, encode=encode, replay=replay)
