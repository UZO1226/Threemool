"""Count actual decisions and compare their timing and delivered aeration."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

def audit(root):
    rows = []
    for seed in range(10, 15):
        for stage in ("fit", "check"):
            folder = root / f"s{seed}" / stage
            records = {}
            for method in ("opening", "fresh", "stale", "proposals"):
                for world in ("raw", "refit"):
                    with np.load(folder / world / f"{method}.npz") as trace:
                        values = trace["when"], trace["selected"], trace["code"][::5]
                    if world == "raw":
                        records[method] = values
                    else:
                        for raw, refit in zip(records[method], values, strict=True):
                            np.testing.assert_array_equal(raw, refit)
            when, choice, code = records["fresh"]
            rows.append(dict(seed=seed, stage=stage, days=len(code), bound=sum(when>=0),
                             after_opening=sum(when>0), executed=sum(code>0),
                             executed_after_binding=sum((code>0) & ((code-1)//3>when)),
                             different_stale_choice=sum(choice!=records["stale"][1]),
                             different_stale_schedule=sum(code!=records["stale"][2]),
                             different_opening_schedule=sum(code!=records["opening"][2])))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    df = audit(Path(sys.argv[1]))
    df.to_csv(sys.argv[2], index=False)
    print(df.drop(columns="seed").groupby("stage").sum().T)
