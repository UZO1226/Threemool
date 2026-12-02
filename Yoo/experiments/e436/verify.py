"""Verify date alignment and independently reduce saved trajectories and condition means."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def verify(root):
    pairs = pd.read_csv(HERE / "pairs.csv").set_index(["seed", "stage", "world", "day", "member"])
    metrics = pd.read_csv(HERE / "cells.csv").set_index(["seed", "stage", "world"])
    hashes = []
    for (seed, stage, world), cell in metrics.iterrows():
        folder = f"s{seed}"
        path = root / "e436_neutral_morning" / folder / f"{stage}_{world}.npz"
        with np.load(path) as run, np.load(root / "e325_overnight" / folder / stage / world / "neutral.npz") as archive:
            for i, field in enumerate(("air", "nh4", "max_do")):
                np.testing.assert_array_equal(run["carry"][:, :, i], archive[field][:, 96:])
            assert len(np.unique(run["day"])) == 12
            keys = [(seed, stage, world, d, m) for d, m in zip(run["day"], run["member"])]
            table = pairs.loc[keys]
            np.testing.assert_array_equal(table.morning.to_numpy(), archive["next_day"])
            a, b = run["carry"], run["reset"]
            d = (a - b).mean(axis=1)
            excess = lambda t, j, cap: (t[:, :, j] > cap).astype(int)
            values = np.column_stack((6 * d[:, 0], 15 * (excess(a, 1, 4) - excess(b, 1, 4)).sum(1),
                                      15 * (excess(a, 2, 2) - excess(b, 2, 2)).sum(1), d[:, 1], abs(d[:, 1])))
            cols = ["air", "nh_minutes", "do_minutes", "mean_nh4", "abs_mean_nh4"]
            np.testing.assert_allclose(values, table[cols], atol=1e-9, rtol=0)
            # First reduce over the five members in each date as in the team comparison.
            np.testing.assert_allclose(values.reshape(12, 5, 5).mean(1).mean(0), cell[cols].to_numpy(float),
                                       atol=1e-9, rtol=0)
            assert cell.within_reference == (values[:, 4].mean() <= .03)
        hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {folder}/{path.name}")
    assert len(hashes) == 20
    (HERE / "trajectories.sha256").write_text("\n".join(hashes) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root)
