"""Calculate a single water metric's tight lower bound for the two infeasible periods."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from availability import HERE, control, directions, grouped


def floors(root):
    values = []
    for seed, stage in ((11,"fit"), (13,"check")):
        for world in control.dose.pi.WORLDS:
            days, _, _, _, _, effects = grouped.load_run(root, seed, stage, world)
            sign = directions(root, seed, stage, world)
            _, index = np.unique(days, return_inverse=True)
            for mode, group in (("day",index), ("day_sign",3*index+sign+1), ("row",np.arange(len(days)))):
                lower = sum(effects[:, group == g].sum(1).min(0) for g in np.unique(group))
                for i, end in enumerate((95,120)):
                    values.append(dict(seed=seed,stage=stage,world=world,mode=mode,end=end,
                                       nh_min=lower[i,1],do_min=lower[i,2],mean_nh_min=lower[i,3]))
    pd.DataFrame(values).to_csv(HERE/"water_floors.csv", index=False)


if __name__ == "__main__":
    floors(Path(sys.argv[1]))
