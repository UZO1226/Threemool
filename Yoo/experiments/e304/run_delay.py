"""Operate the timing policies; verify matched dates, profiles and the exact immediate control."""
import numpy as np
from delay import METHODS, MatchedSchedule, encode, fit, replay
from run_load import main

PROJECT = "e304_matched_delay"


def verify(root, stage, seed):
    path = root / PROJECT / f"s{seed}"
    original = root / "e302_load_crossing" / f"s{seed}"
    for world in ("raw", "refit"):
        cell = path / stage / world
        with np.load(cell / "immediate.npz") as immediate:
            base = immediate["code"]
            if stage in ("fit", "check"):
                with np.load(original / stage / world / "load.npz") as parent:
                    assert set(parent.files) == set(immediate.files)
                    for k in immediate.files:
                        np.testing.assert_array_equal(parent[k], immediate[k])
            allowed = ((base >= 4) & (base <= 18))
            for method in METHODS:
                with np.load(cell / (method + ".npz")) as trace:
                    codes = trace["code"]
                    np.testing.assert_array_equal(codes > 0, base > 0)
                    assert ((codes == base) | (allowed & (codes == base + 3))).all()
                    if method == "always_wait":
                        np.testing.assert_array_equal(codes, base + 3 * allowed)


if __name__ == "__main__":
    main(project=PROJECT, signals={m:m for m in METHODS}, planner=fit, validate=verify,
         controller=MatchedSchedule, encode=encode, replay=replay)
