"""Recompute nominal and boundary-corrected scores from executed traces."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e438"))
from certificate import physical


def verify(root, directory, seed, methods, table):
    folder = f"s{seed}"
    records = []
    for stage in ("fit", "check"):
        for world in ("raw", "refit"):
            with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as neutral, np.load(
                    root/"e438_robust_flow_allocation"/folder/f"{stage}_{world}.npz") as tail:
                reference = np.stack([neutral[k] for k in ("air", "nh4", "max_do")], axis=-1)
                for method, suffix in methods.items():
                    path = directory/folder/f"{stage}_{world}{suffix}.npz"
                    with np.load(path) as archive:
                        trace = archive["trace"]
                        ids = np.searchsorted(tail["masks"], archive["mask"])
                        np.testing.assert_array_equal(tail["masks"][ids], archive["mask"])
                        for key in ("day", "member"):
                            np.testing.assert_array_equal(neutral[key], archive[key])
                            np.testing.assert_array_equal(tail[key], archive[key])
                    for end in ("day", "carry", "nh4", "water"):
                        if end in ("day", "carry"):
                            n = 95 if end == "day" else 120
                            actual, baseline = trace[:, :n], reference[:, :n]
                        else:
                            actual = np.concatenate((trace[:, :96], tail[end][ids, np.arange(len(ids))]), axis=1)
                            baseline = np.concatenate((reference[:, :96], tail[f"neutral_{end}"]), axis=1)
                        a, b = (physical(t).mean(axis=0) for t in (actual, baseline))
                        d = a-b
                        saving = -100*d[0]/b[0]
                        row = table.loc[seed, stage, world, method, end]
                        np.testing.assert_allclose([*d, saving], row[["air","nh","do","mean_nh4","saving_pct"]].to_numpy(float),
                                                   rtol=0, atol=1e-8)
                        assert row.safe == (d[1:] <= np.array([0,0,.05])+1e-9).all()
                        assert row.half == (row.safe and saving >= .5-1e-9)
                    records.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {folder}/{path.name}")
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    frame = pd.read_csv(HERE/"metrics.csv").set_index(["seed","stage","world","method","endpoint"])
    hashes = []
    for seed in range(10,15):
        hashes.extend(verify(args.root, args.root/"e446_temporal_leaf_actions", seed, {"grouped": ""}, frame))
    (HERE/"trajectories.sha256").write_text("\n".join(hashes)+"\n")
