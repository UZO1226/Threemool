"""Operate and check the common upstream trigger in both simulated plants."""
import numpy as np
from week_response import METHODS, TriggerResponse, encode, fit, replay, verify_stream
from load_rule import Rule
from run_load import main

PROJECT = "e307_week_response"


def validate(root, stage, seed, *, project=PROJECT, methods=METHODS, matched="same_sample",
             parent_project="e306_trigger_response", parent_method="full_response",
             cancel_only="crossfit_cancel"):
    cell = root / project / f"s{seed}"
    historical = stage in ("fit", "check")
    parent = root / parent_project / f"s{seed}"
    with np.load(cell / f"rules_{stage}.npz") as locked:
        base = locked[matched][:, :11]
        for m in methods:
            np.testing.assert_array_equal(locked[m][:, :11], base)
        if historical:
            with np.load(parent / f"rules_{stage}.npz") as old:
                np.testing.assert_array_equal(locked[matched], old[parent_method])
    anchors = [Rule(int(r[0]), int(r[1]), bool(r[2]), int(r[3]), tuple(r[4:])) for r in base]
    for world in ("raw", "refit"):
        for method in methods:
            with np.load(cell / stage / world / (method + ".npz")) as trace:
                code = trace["code"]
                original = verify_stream(anchors, "load", trace["readings"])
                slot = (original - 1) // 3
                chosen = (code - 1) // 3
                delayed = (slot >= 1) & (slot <= 5) & (chosen == slot + 1)
                assert ((code == 0) | ((original > 0) & ((slot == chosen) | delayed))).all()
                if method == cancel_only:
                    assert ((code == 0) | (code == original)).all()
                if historical and method == matched:
                    with np.load(parent / stage / world / (parent_method + ".npz")) as old:
                        for key in old.files:
                            np.testing.assert_array_equal(trace[key], old[key])


if __name__ == "__main__":
    main(project=PROJECT, signals={m: m for m in METHODS}, planner=fit, validate=validate,
         controller=TriggerResponse, encode=encode, replay=replay)
