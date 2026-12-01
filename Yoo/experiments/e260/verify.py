"""Check intervention pairing and common initial inputs independently of the factorial report."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/jio/fcsrl_src/results")
FIELDS = ["air", "nh", "do"]


def check(root, partial=False):
    folder = root / "e260_cross"
    metrics = None if partial else pd.read_csv(folder / "metrics.csv").set_index(
        ["period", "controller", "plant", "seed", "model"], verify_integrity=True)
    data = pd.read_pickle(root / "e139/main/prefix148/prepared/data.pkl")
    calendar = data["days"]["val"]
    for prefix in (108, 148):
        prepared = pd.read_pickle(root / f"e139/main/prefix{prefix}/prepared/data.pkl")
        val = prepared["days"]["val"]
        frame = prepared["data"].loc[val[0]:val[-1]]
        active = frame.groupby(frame.index.normalize()).cumcount() < 95
        total = frame.loc[active, [f"air{k}" for k in range(1, 6)]].sum(axis=1, skipna=False)
        # Both calendars use recorded zone fractions on every evaluated transition.
        assert len(total) == 40 * 95 and total.gt(1).all()
    expected = [(day, member) for day in calendar for member in range(5)]
    first = {}
    rows = []
    for seed, model, c, p in product(range(10, 15), ("raw", "refit"), (108, 148), (108, 148)):
        if c == p == 148:
            paths = [root / "e201" / model / f"p148_s{seed}" / f"shield_actor_{rate}.npz" for rate in (1000, 900)]
        else:
            paths = [folder / f"c{c}_p{p}" / model / f"s{seed}_{rate}.npz" for rate in (1000, 900)]
        if partial and not all(path.exists() for path in paths):
            continue
        arms = []
        for rate, path in zip((1000, 900), paths):
            with np.load(path) as z:
                assert list(zip(z["day"], z["member"])) == expected
                cut = z["proposed_air"][:, 0]
                key = (seed, c, rate)
                if key in first:
                    np.testing.assert_array_equal(cut, first[key])
                first[key] = cut
                measured = z["air"]
                assert measured.shape == (200, 95) and (measured >= 0).all() and (measured <= 9000).all()
                arms.append(np.column_stack([.25 * measured.sum(axis=1),
                                             15 * np.count_nonzero(z["nh4"] > 4, axis=1),
                                             15 * np.count_nonzero(z["max_do"] > 2, axis=1)]))
        np.testing.assert_allclose(first[seed,c,900], .9*first[seed,c,1000], atol=.002, rtol=0)
        delta = (arms[1] - arms[0]).reshape(40, 5, 3).mean(axis=1)[20:].mean(axis=0)
        rows.append(dict(seed=seed, model=model, controller=c, plant=p, **dict(zip(FIELDS, delta))))
        if metrics is not None:
            np.testing.assert_allclose(metrics.loc[("late", c, p, seed, model), FIELDS].to_numpy(float), delta, atol=1e-8)
    if not partial:
        assert len(rows) == 40 and len(metrics) == 50
    print(f"Checked day/member identity, first proposal scaling, and daily integration for {len(rows)} complete late cells.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, default=ROOT, nargs="?")
    parser.add_argument("--partial", action="store_true")
    a = parser.parse_args()
    check(a.root, a.partial)
