"""Aggregate verified continuation decisions and compare the zero-tail control to e388."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e380"))
import value


def run(root):
    metrics, choices, calibration = [], [], []
    for seed in range(10, 15):
        folder = root / "e389_learned_continuation" / f"s{seed}"
        calibration.append(pd.read_csv(folder / "calibration.csv"))
        for world in value.WORLDS:
            day, member, code, arms = value.directions.load(root, seed, "check", world)
            with np.load(folder / (world + ".npz")) as f:
                for field, data in (("day", day), ("member", member), ("code", code)):
                    np.testing.assert_array_equal(f[field], data)
                picks, primary = f["picks"], f["trace"]
            assert np.all(picks[code == 0] == 0)
            for j, method in enumerate(("zero", "full", "calibrated")):
                key = dict(seed=seed, world=world, method=method)
                selected = np.stack([arms[value.NAMES[a]][i] for i, a in enumerate(picks[:, j])])
                if method == "calibrated":
                    np.testing.assert_array_equal(selected, primary)
                choices.extend(dict(**key, day=d, member=m, choice=value.NAMES[a])
                               for d, m, a in zip(day, member, picks[:, j]))
                for end in (95, 120):
                    ref = value.physical(arms["off"], end)
                    diff = value.physical(selected, end) - ref
                    mean = diff.mean(0)
                    pct = -100*mean[0]/ref[:, 0].mean()
                    safe = (mean[1:] <= [0., 0., .05]).all()
                    metrics.append(dict(**key, end=end, saving_pct=pct, safe=safe, half=safe and pct>=.5,
                                        hurt_water=(diff[:, 1:]>[0., 0., .05]).any(axis=1).sum(),
                                        **dict(zip(value.directions.old.scores.MEASURES, mean))))
    metrics = pd.DataFrame(metrics)
    key = ["seed", "world", "end"]
    old = pd.read_csv(HERE.parent / "e388/metrics.csv").query("method=='six'").set_index(key).sort_index()
    match = metrics.query("method=='zero'").set_index(key).sort_index()
    cols = old.columns.drop("method")
    pd.testing.assert_frame_equal(old[cols], match[cols], atol=1e-8, rtol=0)
    metrics.to_csv(HERE / "metrics.csv", index=False)
    metrics.groupby(["method", "seed"]).half.all().to_csv(HERE / "by_seed.csv")
    pd.concat(calibration, ignore_index=True).to_csv(HERE / "calibration.csv", index=False)
    pd.DataFrame(choices).to_csv(HERE / "decisions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
