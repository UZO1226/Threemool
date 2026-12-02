"""Recalculate the paired physical comparisons from the two deployed trajectories."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MEASURES = ["air", "nh", "do", "mean_nh4"]


def physical(traces, end):
    values = traces[:, :end]
    return np.array([values[..., 0].sum(dtype=np.float64) * .25 / len(values),
                     np.count_nonzero(values[..., 1] > 4) * 15 / len(values),
                     np.count_nonzero(values[..., 2] > 2) * 15 / len(values),
                     values[..., 1].mean(dtype=np.float64)])


def compare(root, seed):
    dest = root / "e420_physical_cost_policy" / f"s{seed}"
    measured = pd.read_csv(dest / "metrics.csv").set_index(["stage", "world", "method", "end"])
    records = []
    for stage in ("fit", "check"):
        for world in ("raw", "refit"):
            with np.load(root / "e325_overnight" / f"s{seed}" / stage / world / "neutral.npz") as old:
                neutral = np.stack([old[k] for k in ("air", "nh4", "max_do")], axis=-1)
                day, member = old["day"], old["member"]
            traces, masks = {}, {}
            for method in ("water_air", "air"):
                with np.load(dest / f"{stage}_{world}_{method}.npz") as data:
                    np.testing.assert_array_equal(data["day"], day)
                    np.testing.assert_array_equal(data["member"], member)
                    traces[method] = data["trace"]
                    masks[method] = data["mask"]
                    assert not masks[method][data["code"] == 0].any()
                    assert max(int(i).bit_count() for i in masks[method]) <= 2
            changed = masks["water_air"] != masks["air"]
            same = np.all(traces["water_air"] == traces["air"], axis=(1, 2))
            np.testing.assert_array_equal(~changed, same)
            for end in (95, 120):
                base = physical(neutral, end)
                value = {m:physical(trace, end) for m,trace in traces.items()}
                for m, result in value.items():
                    expected = measured.loc[(stage, world, m, end)]
                    np.testing.assert_allclose(result - base, expected[MEASURES].to_numpy(float), atol=1e-8, rtol=0)
                    np.testing.assert_allclose(-100 * (result[0] / base[0] - 1), expected.saving_pct, atol=1e-10, rtol=0)
                difference = value["water_air"] - value["air"]
                records.append(dict(seed=seed, stage=stage, world=world, end=end,
                                    changed_paths=int(changed.sum()), changed_dates=len(set(day[changed])),
                                    extra_saving_pct=-100*difference[0]/base[0], **dict(zip(MEASURES, difference))))
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    args = p.parse_args()
    seeds = [args.seed] if args.seed is not None else range(10, 15)
    table = pd.DataFrame([row for seed in seeds for row in compare(args.root, seed)])
    if args.seed is None:
        table.to_csv(HERE / "paired_policy.csv", index=False)
    else:
        print(table.to_string(index=False))
