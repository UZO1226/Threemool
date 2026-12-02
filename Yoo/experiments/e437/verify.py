"""Reintegrate corrected morning tails and compare paired 30-hour decisions."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NAMES = ("air", "nh", "do", "mean_nh4")


def units(trace):
    result = np.empty_like(trace, shape=(*trace.shape[:-1], 4))
    result[:, :, 0] = trace[:, :, 0] * .25
    result[:, :, 1] = (trace[:, :, 1] > 4) * 15
    result[:, :, 2] = (trace[:, :, 2] > 2) * 15
    result[:, :, 3] = trace[:, :, 1] / 120
    return result


def verify(root, seed):
    dest = root / "e437_paired_midnight" / f"s{seed}"
    metrics = pd.read_csv(dest / "metrics.csv").query("end == 120")
    records, hashes = [], []
    for (stage, world, method), group in metrics.groupby(["stage", "world", "method"]):
        cell = group.set_index("correction")
        path = dest / f"{stage}_{world}_{method}.npz"
        with np.load(path) as run, np.load(root / "e325_overnight" / f"s{seed}" / stage / world / "neutral.npz") as ref:
            np.testing.assert_array_equal(run["day"], ref["day"])
            np.testing.assert_array_equal(run["member"], ref["member"])
            original = cell.loc["carry"]
            prefix_air = ref["air"][:, :96].sum(1) * .25
            for key in ("nh4", "water"):
                delta_air = prefix_air + (run[f"neutral_{key}"][:, :, 0] * .25).sum(1)
                correction = (units(run[key]) - units(run[f"neutral_{key}"])
                              - units(run["carry"]) + units(run["neutral_carry"])).sum(1).mean(0)
                change = cell.loc[key, list(NAMES)].to_numpy(float) - original[list(NAMES)].to_numpy(float)
                np.testing.assert_allclose(correction, change, atol=1e-8, rtol=0)
                new = cell.loc[key]
                np.testing.assert_allclose(-100 * new.air / delta_air.mean(), new.saving_pct, atol=1e-9, rtol=0)
                records.append(dict(seed=seed, stage=stage, world=world, method=method, correction=key,
                                    original_pass=original.half, corrected_pass=new.half,
                                    original_saving_pct=original.saving_pct, corrected_saving_pct=new.saving_pct,
                                    **dict(zip(NAMES, correction))))
        hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  s{seed}/{path.name}")
    assert len(hashes) == 10
    pd.DataFrame(records).to_csv(dest / "paired_changes.csv", index=False)
    (dest / "trajectories.sha256").write_text("\n".join(hashes) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    args = p.parse_args()
    if args.seed is not None:
        verify(args.root, args.seed)
    else:
        dirs = [args.root / "e437_paired_midnight" / f"s{s}" for s in range(10, 15)]
        pd.concat([pd.read_csv(d / "paired_changes.csv") for d in dirs]).to_csv(HERE / "paired_changes.csv", index=False)
        (HERE / "trajectories.sha256").write_text("".join((d / "trajectories.sha256").read_text() for d in dirs))
