"""Summarize paired control changes from archived paths and e163 simulations."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/jio/fcsrl_src/results")
OUT = ROOT / "e163/main"


def summarize():
    offsets = np.random.default_rng(0).integers(40, size=(10000, 8))
    blocks = ((offsets[:, :, None] + np.arange(5)) % 40).reshape(-1, 40)
    rows = []
    for ev in ("v11", "past148"):
        frame = pd.read_csv(OUT / f"control_{ev}.csv")
        native = ROOT / f"e155/main/log_val_{ev}_fcsrl_s0_shield_1000.npz"
        files = {"park": native, "trend_brake": OUT / f"trajectory_{ev}.npz"}
        values = {}
        for name, path in files.items():
            daily = frame[frame.arm == name].sort_values("day")
            with np.load(path) as log:
                assert (len(daily), log["air"].shape) == (40, (200, 95))
                np.testing.assert_array_equal(log["day"].reshape(40, 5), np.tile(daily.day, (5, 1)).T)
                np.testing.assert_array_equal(log["member"], np.tile(np.arange(5), 40))
                for metric, key, scale in [("air", "air", .25), ("nh4_min", "v_nh4", 15),
                                            ("do_min", "v_do", 15), ("intervention_pct", "used", 100/95)]:
                    series = log[key].sum(axis=1).reshape(40, 5).mean(axis=1) * scale
                    np.testing.assert_allclose(daily[metric], series, rtol=1e-12, atol=1e-12)
                    values[name, metric] = series
        for metric in ("air", "nh4_min", "do_min", "intervention_pct"):
            original = values["park", metric]
            modified = values["trend_brake", metric]
            diff = modified - original
            low, high = np.quantile(diff[blocks].mean(axis=1), [.025, .975])
            rows.append(dict(model=ev, metric=metric, park=original.mean(), trend_brake=modified.mean(),
                             difference=diff.mean(), low=low, high=high))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "control_summary.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    summarize()
