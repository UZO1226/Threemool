"""Count operated decisions separately from the time the policy inspected its sensors."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from inspection import METHODS
from run_load import save_complete


def audit(root, stages=("fit", "check")):
    project = root / "e310_joint_inspection"
    rows = []
    for seed in range(10, 15):
        for stage in stages:
            cell = project / f"s{seed}"
            with np.load(cell / f"rules_{stage}.npz") as rules:
                anchors = {m: rules[m][:, 0].astype(int) for m in METHODS}
            codes = {}
            for method in METHODS:
                with np.load(cell / stage / "raw" / (method + ".npz")) as trace:
                    codes[method] = trace["code"][::5]
            for method in METHODS:
                slot = (anchors[method] - 1) // 3
                code = codes[method]
                for i, c in enumerate(code):
                    rows.append(dict(seed=seed, stage=stage, index=i, method=method, slot=slot[i],
                                     action=c, cancelled=(slot[i]>=0 and c==0),
                                     deferred=(c>0 and (c-1)//3>slot[i]),
                                     different_time=slot[i] != (anchors["sequential"][i]-1)//3,
                                     different_action=c != codes["sequential"][i]))
    frame = pd.DataFrame(rows)
    save_complete(frame, project / "historical_choices.csv")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
