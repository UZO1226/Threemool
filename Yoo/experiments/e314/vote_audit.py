"""For each operated day, record quorum, proposal timing spread and the final decisions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from voting import METHODS, decide, replay_member
from trigger_response import Response, Rule
from run_load import save_complete


def decode(r):
    clock = Rule(int(r[0]), int(r[1]), bool(r[2]), int(r[3]), tuple(r[4:11]))
    return Response(clock, int(r[11]), r[12], int(r[13]), int(r[14]))


def audit(root):
    project = root / "e314_temporal_votes"
    rows = []
    for seed in range(10, 15):
        for stage in ("fit", "check"):
            cell = project / f"s{seed}"
            with np.load(cell / f"rules_{stage}.npz") as saved:
                days = saved["day"]
                models = saved["cumulative"].reshape(len(days), -1, saved["all_days"].shape[1])
            used = {}
            for method in METHODS:
                with np.load(cell / stage / "raw" / (method + ".npz")) as trace:
                    used[method] = trace["code"][::5]
                    windows = trace["readings"]
            for i, group in enumerate(models):
                votes = np.array([replay_member([decode(r)], "load", windows[i:i+1])[0] for r in group])
                for m in ("same_clock", "cumulative"):
                    assert used[m][i] == decide(votes, m)
                clocks = (votes[votes > 0]-1)//3
                rows.append(dict(seed=seed, stage=stage, day=days[i], members=len(votes),
                                 active=len(clocks), active_slots=len(np.unique(clocks)),
                                 peak_votes=np.bincount(clocks, minlength=7).max(),
                                 **{m: ids[i] for m, ids in used.items()}))
    save_complete(pd.DataFrame(rows), project / "vote_counts.csv")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
