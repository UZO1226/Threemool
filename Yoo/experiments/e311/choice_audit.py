"""Count real second decisions and match sensor-conditioned actions on the same day."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from reobserve import METHODS
from run_load import save_complete


def audit(root):
    project = root / "e311_second_observation"
    rows = []
    for seed in range(10, 15):
        cell = project / f"s{seed}"
        for stage in ("fit", "check"):
            with np.load(cell / f"rules_{stage}.npz") as saved:
                clock = (saved["retain"][:, 0].astype(int) - 1) // 3
            actions = {}
            for method in METHODS:
                with np.load(cell / stage / "raw" / (method + ".npz")) as run:
                    actions[method] = run["code"][::5]
            original = actions["retain"]
            eligible = (clock >= 0) & (clock < 6) & ((original == 0) | ((original - 1)//3 == clock + 1))
            for method, code in actions.items():
                rows.append(dict(seed=seed, stage=stage, method=method, eligible=eligible.sum(),
                                 changed=(code != original).sum(),
                                 added=((original == 0) & (code > 0)).sum(),
                                 removed=((original > 0) & (code == 0)).sum(),
                                 relabelled=((original > 0) & (code > 0) & (code != original)).sum(),
                                 differs_first=(code != actions["first_reading"]).sum()))
    save_complete(pd.DataFrame(rows), project / "second_choices.csv")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
