"""Compare selection rules on identical post-shield candidates along the metered path."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def compare(root, seed, stage, world):
    folder = root / "e345_metered_pulse" / f"s{seed}" / stage / world
    with np.load(folder / "metered.npz") as data:
        base, full, actual, saved = data["ledger"][data["code"] > 0].reshape(-1, 6, 4).transpose(2, 0, 1)
    delta = (full - base) * .25
    targets = .5 * delta.cumsum(axis=1)
    delivered = np.zeros(len(delta))
    for t in range(6):
        # Compare the two possible cumulative volumes directly to the cumulative target.
        use = np.abs(delivered + delta[:,t] - targets[:,t]) < np.abs(delivered - targets[:,t])
        np.testing.assert_array_equal(np.where(use, full[:,t], base[:,t]), actual[:,t])
        delivered += np.where(use, delta[:,t], 0)
        np.testing.assert_allclose(delivered - targets[:,t], saved[:,t], atol=1e-8, rtol=0)
    outputs = dict(metered=delivered, even=delta[:,::2].sum(axis=1), odd=delta[:,1::2].sum(axis=1))
    rows = []
    for arm, total in outputs.items():
        error = np.abs(total - targets[:,-1])
        rows.append(dict(seed=seed, stage=stage, world=world, arm=arm, blocks=len(error),
                         abs_error_sum=error.sum(), mean_abs_error_m3=error.mean()))
    return rows


def run(root):
    rows = []
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                rows.extend(compare(root,seed,stage,world))
    pd.DataFrame(rows).to_csv(HERE/"matched_tracking.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
