"""Reconstruct the held-member decisions directly from archived physical trajectories."""
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/home/jio/fcsrl_src/results/e229")
ARMS = ("ppo", "frozen", "full")


def relative(trace, record):
    air = 100 * (1 - trace[:, :, 0].sum(1) / record[:, :, 0].sum(1))
    nh = (trace[:, :, 1] - record[:, :, 1]).mean(1)
    nh_minutes = 15 * ((trace[:, :, 1] > 4).sum(1) - (record[:, :, 1] > 4).sum(1))
    do_minutes = 15 * ((trace[:, :, 2] > 2).sum(1) - (record[:, :, 2] > 2).sum(1))
    return np.array([air.mean(), nh.mean(), nh_minutes.mean(), do_minutes.mean()])


def audit():
    summary = pd.read_csv(ROOT / "members.csv").set_index(["world", "arm", "seed", "member"])
    decisions = pd.read_csv(ROOT / "decision.csv").set_index(["arm", "seed"])
    held = {}
    n = 0
    for w in ("raw", "refit"):
        folder = ROOT / "eval" / w
        with np.load(folder / "controls.npz") as ctr, np.load(folder / "policies.npz") as pol:
            np.testing.assert_array_equal(ctr["member"], pol["member"])
            np.testing.assert_array_equal(ctr["day"], pol["day"])
            member = ctr["member"]
            assert len(set(zip(ctr["day"], member))) == 170
            record = ctr["record"]
            traces = {(k, -1): ctr[k] for k in ("planner", "neutral", "record")}
            assert pol["actions"].shape == (24, 170, 7)
            for label, trace in zip(pol["specs"], pol["trace"]):
                arm, seed = label.split("_")
                traces[(arm, int(seed))] = trace
            assert len(traces) == 27
            for (arm, seed), trace in traces.items():
                assert trace.shape == (170, 95, 3) and np.isfinite(trace).all()
                for m in range(5):
                    mask = member == m
                    assert mask.sum() == 34
                    v = relative(trace[mask], record[mask])
                    row = summary.loc[w, arm, seed, m]
                    np.testing.assert_allclose(v, row.iloc[:4].to_numpy(float), atol=1e-10, rtol=0)
                    ok = bool(v[1] <= .05 + 1e-12 and v[2] <= 0 and v[3] <= 0)
                    assert ok == row.water
                    if m == 4:
                        held[w, arm, seed] = v[0], ok
                    n += 1
    for arm in ARMS:
        for seed in range(8):
            paired = []
            for w in ("raw", "refit"):
                saving, ok = held[w, arm, seed]
                extra = arm == "full" and all(saving > held[w, b, seed][0] for b in ("ppo", "frozen"))
                paired.append([ok and saving >= held[w, "planner", -1][0] + 1, ok and extra, ok and saving >= 5])
            np.testing.assert_array_equal(np.all(paired, axis=0), decisions.loc[arm, seed].to_numpy())
    print(f"Raw trajectories match all {n} member summaries and 72 paired decisions.")
    print(decisions.groupby("arm").sum().to_string())


if __name__ == "__main__":
    audit()
