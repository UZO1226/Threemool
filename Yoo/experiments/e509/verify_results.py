"""Independently reconstruct endpoints and check paired signal and forecast-error coverage."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e500"))
from verify import verify

METHODS = ("observed", "total", "water", "context", "split")


def audit(root):
    verify(root, HERE, "e509_actor_rebound", METHODS, tuple(("observed", m) for m in METHODS[1:]))
    keys = ["seed", "stage", "world", "day", "member"]
    decisions = pd.read_csv(HERE / "decisions.csv")
    errors = pd.read_csv(HERE / "errors.csv")
    original = decisions.query("method=='observed'").set_index(keys).sort_index()
    for method in METHODS:
        arm = decisions[decisions.method == method].set_index(keys).sort_index()
        np.testing.assert_array_equal(arm.index, original.index)
        np.testing.assert_array_equal(arm[["neighbors","actor_water","actor_context","original","step"]],
                                      original[["neighbors","actor_water","actor_context","original","step"]])
        e = errors[errors.method == method].set_index(keys).sort_index()
        np.testing.assert_array_equal(e.index, original[original.neighbors > 0].index)
        assert np.isfinite(e[["day_mae","carry_mae"]]).all().all()
        assert (e[["day_mae","carry_mae"]] >= 0).all().all()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    audit(p.parse_args().root)
