"""Independently verify chronology, program execution and permutation expectations."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e541.dose import program
from e581.verify import integrate


def run(root, *, folder_path=HERE, methods=("current", "price", "allocated"), primary="allocated"):
    metrics = pd.read_csv(folder_path/"metrics.csv").set_index(["seed", "stage", "world", "method", "end"])
    logs = pd.read_csv(folder_path/"decisions.csv")
    for (seed, stage, world), g in logs.groupby(["seed", "stage", "world"]):
        folder = f"s{seed}"
        day, member, _, _, state, _, baseline = program(root, folder, stage, world)
        dates = day.astype("datetime64[D]")
        blocked = set(np.r_[dates-1, dates, dates+1])
        use = np.flatnonzero(state["neighbors"])
        g = g.set_index(["day", "member"]).loc[list(zip(day[use], member[use]))]
        for (date, _), entry in g.iterrows():
            for field in ("raw", "refit", "recent"):
                donors = [np.datetime64(token.split("/")[0]) for token in entry[field].split()]
                assert 1 <= len(donors) == len(set(donors)) <= 5
                assert set(donors).isdisjoint(blocked) and max(donors)+1 < np.datetime64(date)
        filename = f"{stage}_{world}.npz"
        with np.load(root/"e570_accept_decline"/folder/filename) as f:
            routes = f["routes"]
            np.testing.assert_array_equal(f["day"], day)
            np.testing.assert_array_equal(f["member"], member)
        with np.load(root/"e416_four_flow_choices"/folder/filename) as f:
            paths = f["paths"]
        with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
            neutral = np.stack([f[k] for k in ("air", "nh4", "max_do")], axis=-1)
        r = np.arange(len(day))
        np.testing.assert_array_equal(paths[routes[0,r],r], baseline)
        for end in (95, 120):
            off = integrate(neutral, end)
            # Compute row-level statistics directly and permute complete programs within dates.
            a, n, o = np.moveaxis(paths[:, :, :end], -1, 0)
            values = np.stack((.25*a.sum(2), 15*(n>4).sum(2), 15*(o>2).sum(2), n.mean(2)), axis=-1)
            for method in (*methods, "shuffle"):
                label = np.zeros(len(r), int)
                label[use] = g[primary if method == "shuffle" else method]
                selected = values[routes[label, r], r].copy()
                if method == "shuffle":
                    for d in np.unique(day[use]):
                        group = use[day[use] == d]
                        totals = [values[routes[p, group], group] for p in permutations(label[group])]
                        selected[group] = np.mean(totals, axis=0)
                diff = selected.mean(0)-off
                gain = -100*diff[0]/off[0]
                v = metrics.loc[seed, stage, world, method, end]
                np.testing.assert_allclose(np.r_[diff, gain], v[["air","nh","do","mean_nh","saving"]].to_numpy(float), rtol=0, atol=2e-8)
                safe = (diff[1:] <= np.array([0.,0.,.05])+1e-9).all()
                assert v.water == safe and v.half == (safe and gain>=.5-1e-9)
    assert len(metrics) == 40*(len(methods)+1)
    print(len(logs), "decisions and", len(metrics), "endpoints including exact within-day permutations")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
