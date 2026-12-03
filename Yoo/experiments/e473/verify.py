"""Check daily agreement and recompute the deterministic and randomized physical results."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("audit_period", HERE.parent/"e463"/"verify.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
PROJECT = "e473_daily_inflow_policy"
METHODS = ("clock", "inflow", "change")


def verify(root):
    audit.verify(root, PROJECT, HERE, METHODS)
    for seed in range(10, 15):
        base = root/PROJECT/f"s{seed}"
        for stage in ("fit", "check"):
            for method in METHODS:
                with np.load(base/f"{stage}_raw_{method}_probs.npz") as a, np.load(
                        base/f"{stage}_refit_{method}_probs.npz") as b:
                    for key in ("day", "member", "masks", "prob"):
                        np.testing.assert_array_equal(a[key], b[key])
                    for day in np.unique(a["day"]):
                        prob = a["prob"][a["day"] == day]
                        np.testing.assert_array_equal(prob, np.tile(prob[0], (5, 1)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    verify(p.parse_args().root)
