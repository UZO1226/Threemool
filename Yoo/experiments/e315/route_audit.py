"""Report which opening state, assignment and scheduled actions differed for each day."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from quality_route import METHODS, loading, quality
from run_load import save_complete


def audit(root):
    out = root / "e315_opening_quality"
    rows = []
    for s in range(10, 15):
        for stage in ("fit", "check"):
            cell = out / f"s{s}"
            with np.load(cell / stage / "raw/quality.npz") as trace:
                opening = trace["readings"][:, 0]
            with np.load(cell / f"rules_{stage}.npz") as saved:
                group = quality(opening)
                for mode in METHODS:
                    if mode == "load":
                        high = loading(opening) >= saved[mode][:, 0]
                    else:
                        high = ~group if mode == "swapped" else group
                    rows_idx = np.arange(len(group))
                    code = saved[mode][rows_idx, np.where(high, 16, 1)].astype(int)
                    with np.load(cell / stage / "raw" / (mode + ".npz")) as trace:
                        final = trace["code"][::5]
                    for i, date in enumerate(saved["day"]):
                        rows.append(dict(seed=s, stage=stage, day=date, method=mode, nh_larger=group[i],
                                         high_rule=high[i], inspection=(code[i]-1)//3, action=final[i]))
    save_complete(pd.DataFrame(rows), out / "daily_routes.csv")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
