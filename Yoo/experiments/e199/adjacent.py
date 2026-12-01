"""Describe immediate and subsequent changes for adjacent registered settings."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def compare(root, output):
    rows = []
    for model in ("raw", "refit"):
        for prefix in (108, 148):
            for seed in range(10, 15):
                folder = root / model / f"p{prefix}_s{seed}"
                for arm in ("actor", "selector", "high_cut"):
                    # Ordered from air-favoring to air-saving within each policy.
                    settings = (1250, 1100, 1000, 900, 800) if arm == "actor" else (-500, -125, 0, 125, 500)
                    previous = None
                    for i, value in enumerate(settings):
                        with np.load(folder / f"{arm}_{value}.npz") as f:
                            air = f["air"]
                        if previous is not None:
                            delta = (air - previous) / 4
                            assert delta[:, 0].max() <= 1e-7
                            first = delta[:, 0].mean()
                            later = delta[:, 1:].sum(1).mean()
                            total = delta.sum(1).mean()
                            np.testing.assert_allclose(first + later, total, atol=1e-8, rtol=0)
                            rows.append(dict(model=model, prefix=prefix, seed=seed, arm=arm,
                                             previous=settings[i - 1], value=value, first_m3=first,
                                             later_m3=later, total_m3=total, reverses=total > 1e-7))
                        previous = air
    pd.DataFrame(rows).to_csv(output / "adjacent.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.root, args.output)
