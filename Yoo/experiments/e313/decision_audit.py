"""Count actual changes of routing, independently of later changes of aeration profile."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from joint_wait import SIGNALS
from reobserve import opportunities
from trigger_response import Response, Rule
from run_load import save_complete


def first_decisions(params, readings):
    waiting, planned = [], []
    for row, d in zip(params, readings, strict=True):
        clock = Rule(int(row[0]), int(row[1]), bool(row[2]), int(row[3]), tuple(row[4:11]))
        first = Response(clock, int(row[11]), row[12], int(row[13]), int(row[14]))
        ids, active, *_ = opportunities(first, d[None])
        waiting.append(active[0])
        planned.append(ids[0])
    return np.asarray(waiting), np.asarray(planned)


def audit(root):
    project = root / "e313_joint_wait"
    rows = []
    for seed in range(10, 15):
        cell = project / f"s{seed}"
        for stage in ("fit", "check"):
            with np.load(cell / stage / "raw/fixed_first.npz") as src:
                readings, fixed = src["readings"], src["code"][::5]
            with np.load(cell / f"rules_{stage}.npz") as locked:
                previous, _ = first_decisions(locked["fixed_first"], readings)
                for method in SIGNALS:
                    wait, planned = first_decisions(locked[method], readings)
                    with np.load(cell / stage / "raw" / (method + ".npz")) as trace:
                        used = trace["code"][::5]
                    np.testing.assert_array_equal(used[~wait], planned[~wait])
                    rows.append(dict(seed=seed, stage=stage, method=method, days=len(used),
                                     wait=wait.sum(), newly_wait=(wait & ~previous).sum(),
                                     stopped_waiting=(~wait & previous).sum(),
                                     executed_after_wait=(wait & (used>0)).sum(),
                                     final_changed=(used!=fixed).sum()))
    save_complete(pd.DataFrame(rows), project / "decision_counts.csv")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
