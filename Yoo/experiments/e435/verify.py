"""Recompute measured controller contrasts and align earlier reference errors by trajectory."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e433"))
from audit import MEASURES, physical


def verify(root, seed):
    dest = root / "e435_clock_neutral" / f"s{seed}"
    comparison = root / "e433_matured_flow_planning" / f"s{seed}"
    metrics = pd.read_csv(dest / "metrics.csv").query("information == 'predicted_actions'")
    measured = metrics.set_index(["stage", "world", "method", "end"])
    earlier = pd.read_csv(HERE.parent / "e432" / "references.csv").query("seed == @seed and active")
    reproduced = pd.read_csv(dest / "references.csv").query("method == 'e432'")
    keys = ["stage", "world", "day", "member"]
    for end in (95, 120):
        original = earlier.set_index(keys).sort_index()
        new = reproduced.query("end == @end").set_index(keys).sort_index()
        pd.testing.assert_index_equal(original.index, new.index)
        np.testing.assert_allclose(original[[f"{k}_{end}" for k in MEASURES]], new[list(MEASURES)],
                                   atol=1e-9, rtol=0)

    contrasts, hashes = [], []
    for stage in ("fit", "check"):
        for world in ("raw", "refit"):
            with np.load(root / "e325_overnight" / f"s{seed}" / stage / world / "neutral.npz") as saved:
                base = np.stack([saved[k] for k in ("air", "nh4", "max_do")], axis=-1)
                days, members = saved["day"], saved["member"]
            with np.load(comparison / f"{stage}_{world}_independent.npz") as saved:
                np.testing.assert_array_equal(saved["day"], days)
                np.testing.assert_array_equal(saved["member"], members)
                fixed, original_masks = saved["trace"], saved["mask"]
            for name in ("clock", "context", "remaining"):
                path = dest / f"{stage}_{world}_{name}.npz"
                hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  s{seed}/{path.name}")
                with np.load(path) as saved:
                    np.testing.assert_array_equal(saved["day"], days)
                    np.testing.assert_array_equal(saved["member"], members)
                    trace, masks = saved["trace"], saved["mask"]
                changed = masks != original_masks
                assert not (trace[~changed] != fixed[~changed]).any()
                for end in (95, 120):
                    actual = physical(trace, end)
                    neutral = physical(base, end)
                    delta = (actual - neutral).mean(axis=0)
                    row = measured.loc[stage, world, name, end]
                    np.testing.assert_allclose(delta, row[list(MEASURES)].to_numpy(float), atol=1e-8, rtol=0)
                    saving = -100 * delta[0] / neutral[:, 0].mean()
                    np.testing.assert_allclose(saving, row.saving_pct, atol=1e-9, rtol=0)
                    assert row.half == (saving >= .5 - 1e-9 and (delta[1:] <= [1e-9, 1e-9, .05 + 1e-9]).all())
                    diff = (actual - physical(fixed, end)).mean(axis=0)
                    contrasts.append(dict(seed=seed, stage=stage, world=world, method=name, end=end,
                                          changed_paths=changed.sum(), changed_days=len(set(days[changed])),
                                          extra_saving_pct=-100 * diff[0] / neutral[:, 0].mean(),
                                          **dict(zip(MEASURES, diff))))
    pd.DataFrame(contrasts).to_csv(dest / "paired_contrasts.csv", index=False)
    (dest / "trajectories.sha256").write_text("\n".join(hashes) + "\n")
    print(seed, "validated", len(hashes), "actual runs and matched reference errors", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    args = parser.parse_args()
    if args.seed is not None:
        verify(args.root, args.seed)
    else:
        dirs = [args.root / "e435_clock_neutral" / f"s{i}" for i in range(10, 15)]
        pd.concat([pd.read_csv(d / "paired_contrasts.csv") for d in dirs]).to_csv(HERE / "paired_contrasts.csv", index=False)
        (HERE / "trajectories.sha256").write_text("".join((d / "trajectories.sha256").read_text() for d in dirs))
