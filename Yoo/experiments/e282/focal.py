"""Reconstruct the two preregistered comparisons and the changed NH4 exceedance intervals."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from summarize import MAPPINGS, daily, classify, verify_original, save_complete


def nh4_intervals(folder, scale):
    with np.load(folder / "0.npz") as b, np.load(folder / f"{scale:g}.npz") as a:
        for name in ("day", "member"):
            np.testing.assert_array_equal(b[name], a[name])
        before, after = b["nh4"], a["nh4"]
        assert before.shape == after.shape == (60, 95)
        delta = (after > 4).astype(int) - (before > 4).astype(int)
        np.testing.assert_array_equal(delta.sum(axis=1)*15, a["outcomes"][:, 1]-b["outcomes"][:, 1])
        ix, t = np.nonzero(delta)
        return pd.DataFrame(dict(day=a["day"][ix], member=a["member"][ix], next_sample=t+1,
                                 nh4_baseline=before[ix,t], nh4_candidate=after[ix,t],
                                 change=delta[ix,t]))


def report(results):
    out = results / "e282_sensor_mapping"
    frames, events = [], []
    for seed, stage, scale in ((13, "fit", 1.), (10, "check", .25)):
        with np.load(results / f"e280_interior/s{seed}/quadratic/extra/proposal.npz") as a:
            direction = a["coefficient"]
        for world in ("raw", "refit"):
            for mapping in MAPPINGS:
                folder = out / f"s{seed}" / world / mapping / stage
                rows = daily(folder, stage, scale, seed, world, mapping, direction)
                frames.append(rows)
                if seed == 10:
                    changed = nh4_intervals(folder, scale)
                    totals = changed.groupby("day").change.sum().reindex(rows.day, fill_value=0)
                    np.testing.assert_allclose(totals.to_numpy()*15/5, rows.nh, rtol=0, atol=1e-10)
                    events.append(changed.assign(world=world, mapping=mapping))
    keys = ["seed","stage","scale","world","mapping"]
    all_days = pd.concat(frames)
    assert len(all_days) == 8*12 and not all_days.duplicated(keys+["day"]).any()
    metrics = classify(all_days.groupby(keys)[["air","base_air","nh","do","mean_nh4"]].mean().reset_index())
    verify_original(metrics, results)
    events = pd.concat(events, ignore_index=True)
    assert not events.duplicated(["world","mapping","day","member","next_sample"]).any()
    for name, frame in (("focal_metrics", metrics), ("quarter_nh4_intervals", events)):
        save_complete(frame, out / f"{name}.csv")
    print(metrics.to_string(index=False), flush=True)
    print(events.groupby(["world","mapping","change"]).size().to_string(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    report(p.parse_args().results)
