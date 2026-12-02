"""Test whether within-day plant responses can rescue the 90-minute binary action."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e341"))
import capacity


def load_cell(root, seed, stage, world):
    cell = Path(f"s{seed}") / stage
    original = root / "e325_overnight" / cell / world
    midpoint = root / "e330_midpoint_opportunity" / cell / (world + ".npz")
    with np.load(midpoint) as early, np.load(original / "interleaved.npz") as keep, np.load(original / "neutral.npz") as base:
        day, member, codes = [early[k] for k in ("day", "member", "code")]
        for k in ("day", "member"):
            np.testing.assert_array_equal(early[k], keep[k])
            np.testing.assert_array_equal(early[k], base[k])
        np.testing.assert_array_equal(codes, keep["code"])
        np.testing.assert_array_equal(early["member"], np.tile(np.arange(5), 12))
        assert len(set(zip(day, member))) == 60
        keep_path, neutral = [np.stack([a[k] for k in ("air", "nh4", "max_do")], axis=-1)
                              for a in (keep, base)]
        paths = np.stack([keep_path, early["release"]])
        for row, code in enumerate(codes):
            stop = 6 * ((code - 1) // 3) + 6 if code else 120
            np.testing.assert_array_equal(paths[0, row, :stop], paths[1, row, :stop])
    return day, member, paths, neutral, capacity.contributions(paths, neutral)


def run(root):
    tables = ([], [], [], [])
    for seed in range(10, 15):
        for stage in ("fit", "check"):
            key = dict(seed=seed, stage=stage)
            cells = {w: load_cell(root, seed, stage, w) for w in ("raw", "refit")}
            for w in cells:
                capacity.evaluate({w: cells[w]}, "free", key, tables)
            for mode in ("calendar", "paired_member"):
                capacity.evaluate(cells, mode, key, tables)
    bounds, witness, metrics, minima = map(pd.DataFrame, tables)
    ref = pd.read_csv(HERE.parent / "e330/bounds.csv")
    chk = bounds[bounds["mode"] == "calendar"].merge(ref, on=["seed","stage"], validate="one_to_one")
    np.testing.assert_allclose(chk.exact, chk.best_pct, atol=1e-7, rtol=0, equal_nan=True)
    np.testing.assert_array_equal(chk.feasible, chk.safe > 0)
    paired = bounds.groupby(["seed", "stage", "mode"]).agg(
        feasible=("feasible","all"), half=("half","all"), positive=("positive","all"),
        worst=("exact","min")).reset_index()
    paired.loc[~paired.feasible, "worst"] = np.nan
    ranks = paired.pivot(index=["seed","stage"], columns="mode", values="worst").fillna(-np.inf)
    assert (ranks.calendar <= ranks.paired_member + 1e-7).all()
    assert (ranks.paired_member <= ranks.free + 1e-7).all()
    old = pd.read_csv(HERE.parent / "e330/six_conditions.csv")
    six = old[["seed", "world", "prior_pct", "prior_nh"]].merge(
        minima.query("mode=='free' and stage=='fit' and end==120"), on=["seed","world"], validate="one_to_one")
    for name, rows in (("bounds", bounds), ("witness", witness), ("metrics", metrics),
                       ("minima", minima), ("by_seed", paired), ("six_conditions", six)):
        rows.to_csv(HERE / f"{name}.csv", index=False)
    print(paired.groupby(["mode","seed"])[["positive","half"]].all().groupby("mode").sum())
    print(paired.groupby(["mode","stage"])[["positive","half"]].sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
