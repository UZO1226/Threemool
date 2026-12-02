"""Count daily timetable and physical schedule changes between factorial conditions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from components import METHODS, quality
from run_load import save_complete


def audit(root):
    project = root / "e316_clock_response"
    rows = []
    for seed in range(10, 15):
        for stage in ("fit", "check"):
            cell = project / f"s{seed}"
            with np.load(cell / stage / "raw/both.npz") as ref:
                high = quality(ref["readings"][:, 0])
            with np.load(cell / f"rules_{stage}.npz") as rules:
                for method in METHODS:
                    ids = rules[method][np.arange(len(high)), np.where(high,16,1)]
                    with np.load(cell / stage / "raw" / (method + ".npz")) as trace:
                        actions = trace["code"][::5]
                    for d, h, t, a in zip(rules["day"], high, (ids.astype(int)-1)//3, actions, strict=True):
                        rows.append(dict(seed=seed, stage=stage, day=d, nh_larger=h, method=method, clock=t, action=a))
    save_complete(pd.DataFrame(rows), project / "daily_components.csv")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
