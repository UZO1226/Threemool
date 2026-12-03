"""Count dates where an alternative can reduce both worlds' mean daily NH4 exceedance."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from authority import HERE, PROJECT, budget, dose


def opportunities(root):
    out = []
    for seed in range(10, 15):
        for stage in ("fit", "check"):
            worlds = []
            for world in dose.pi.WORLDS:
                with np.load(root/PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
                    days, members, menu = (f[k] for k in ("day", "member", "routes"))
                with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
                    np.testing.assert_array_equal(f["day"], days)
                    np.testing.assert_array_equal(f["member"], members)
                    nh = budget.physical(f["paths"])[..., 1]
                sums = nh[menu, np.arange(len(days))]
                worlds.append(sums-sums[:1])
            for day in np.unique(days):
                deltas = np.stack(worlds)[:, :, days == day].mean(2)
                worst = deltas.max(0)
                out.append(dict(seed=seed, stage=stage, day=day, best_common_minutes=worst.min(),
                                program=int(worst.argmin())))
    pd.DataFrame(out).to_csv(HERE/"water_dates.csv", index=False)


if __name__ == "__main__":
    opportunities(Path(sys.argv[1]))
