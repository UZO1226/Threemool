"""Audit locked inspection times and both diagonal reference policies."""
import numpy as np
from components import Controller, METHODS, encode, fit, inputs, replay
from run_load import main

PROJECT = "e316_clock_response"


def validate(root, stage, seed):
    cell = root / PROJECT / f"s{seed}"
    parent = root / "e315_opening_quality" / f"s{seed}"
    historical = stage in ("fit", "check")
    with np.load(cell / f"rules_{stage}.npz") as rules:
        for new, clock in (("clock_only", "both"), ("response_only", "neither")):
            for idx in (1, 16):
                np.testing.assert_array_equal((rules[new][:, idx]-1)//3, (rules[clock][:, idx]-1)//3)
        if historical:
            with np.load(parent / f"rules_{stage}.npz") as old:
                for method, ref in (("both", "quality"), ("neither", "pooled")):
                    np.testing.assert_array_equal(rules[method], old[ref])
                    for world in ("raw", "refit"):
                        with np.load(cell/stage/world/(method+".npz")) as a, np.load(parent/stage/world/(ref+".npz")) as b:
                            for key in b.files:
                                np.testing.assert_array_equal(a[key], b[key])


if __name__ == "__main__":
    main(project=PROJECT, signals={m:m for m in METHODS}, planner=fit, validate=validate,
         controller=Controller, encode=encode, replay=replay, read_inputs=inputs)
