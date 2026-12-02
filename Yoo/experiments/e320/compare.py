"""Summarize paired changes when the gate is kept but its base controllers are refitted."""
from pathlib import Path
import sys
import pandas as pd

def compare(folder, stages):
    rows = []
    for seed in range(10, 15):
        for stage in stages:
            data = pd.read_csv(folder / f"s{seed}" / f"schedules_{stage}.csv")
            assert not data.duplicated(["parity", "day"]).any()
            for parity, dates in data.groupby("parity"):
                rows.append(dict(seed=seed, stage=stage, parity=parity, days=len(dates),
                                 changed=(dates.fixed != dates.refit).sum(),
                                 switched_on=((dates.fixed == 0) & (dates.refit > 0)).sum(),
                                 switched_off=((dates.fixed > 0) & (dates.refit == 0)).sum(),
                                 pooled=dates.pooled_changed.sum(), low=dates.low_changed.sum(),
                                 high=dates.high_changed.sum()))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    folder, *stages = sys.argv[1:]
    summary = compare(Path(folder), stages)
    print(summary.to_csv(index=False), end="")
