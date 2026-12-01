"""Tabulate the precommitted and hindsight schedules from the measured single-change outcomes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from prescribe import STAGES, WORLDS, by_date, fit, oracles, prescribe
from run_common import read_tables
from shared_bound import shared_bound
from verify_common import choose, from_sensor


def opportunities(root, stage, seed):
    data = by_date(read_tables(root, seed, stage, False))
    use = np.arange(len(data["day"]))
    if stage in ("early", "late"):
        use = use[-20:]
        start = "2021-09-11" if stage == "early" else "2021-10-21"
        np.testing.assert_array_equal(data["day"][use], pd.date_range(start, periods=20).strftime("%Y-%m-%d"))
    else:
        assert len(use) == 12
    cost = data["cost"][:, use]
    volume = data["volume"][:, use]
    model = fit(root, seed)
    inputs = data["obs"][use]
    morning = prescribe(model, inputs, "neighbors_common")
    np.testing.assert_array_equal(morning, [from_sensor(model, x, "neighbors_common") for x in inputs])
    shared, split = oracles(dict(cost=cost, volume=volume))
    ix = np.arange(len(use))
    np.testing.assert_array_equal(shared, [choose(cost, volume, [i], False) for i in ix])
    bound = shared_bound(cost, volume)["upper_pct"]
    rows = []
    for w, world in enumerate(WORLDS):
        np.testing.assert_array_equal(split[w], [choose(cost[w:w+1], volume[w:w+1], [i], False) for i in ix])
        row = dict(seed=seed, world=world, days=len(ix), different_selections=(split[0] != split[1]).sum(),
                   common_bound_pct=bound)
        for label, codes in (("morning", morning), ("common", shared), ("split", split[w])):
            outcomes = cost[w, ix, codes]
            if label != "morning":
                assert (outcomes[:, 1:] <= [0., 0., .05]).all()
            row[label + "_pct"] = 100 * outcomes[:, 0].sum() / volume[w].sum()
            nh, do, mean = outcomes[:, 1:].mean(axis=0)
            row[label + "_water_pass"] = nh <= 0 and do <= 0 and mean <= .05
        rows.append(row)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=STAGES)
    args = p.parse_args()
    rows = [row for seed in range(10, 15) for row in opportunities(args.root, args.stage, seed)]
    print(pd.DataFrame(rows).to_csv(index=False), end="")
