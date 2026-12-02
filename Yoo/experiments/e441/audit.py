"""Verify exported second decisions and pair their realized paths with each control."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e438"))
from certificate import physical

FEATURES = ("nh_change", "do_change", "air_30m", "nh_now", "do_now", "flow_gap")
FIELDS = ("air", "nh", "do", "mean_nh4")


def verify(root, seed):
    folder = f"s{seed}"
    dest = root / "e441_revise_after_first_flow" / folder
    rules = pd.read_csv(dest / "rules.csv", float_precision="round_trip").set_index(["stage", "method", "day"])
    metrics = pd.read_csv(dest / "metrics.csv").set_index(["stage", "method", "world", "correction", "end"])
    checks, hashes = [], []
    for stage in ("fit", "check"):
        for w in ("raw", "refit"):
            with np.load(root / "e416_four_flow_choices" / folder / f"{stage}_{w}.npz") as saved:
                options, actions, code = saved["paths"], saved["actions"], saved["code"]
                days, members = saved["day"], saved["member"]
            with np.load(root / "e325_overnight" / folder / stage / w / "neutral.npz") as saved:
                neutral = np.stack([saved[k] for k in ("air", "nh4", "max_do")], axis=-1)
            with np.load(root / "e439_direct_flow_rule" / folder / f"{stage}_{w}_sensor.npz") as original:
                initial = original["mask"]
                anchor = original["trace"]
            by_method, all_trace = {}, {}
            with np.load(root / "e438_robust_flow_allocation" / folder / f"{stage}_{w}.npz") as corrected:
                for method in ("anchor", "early", "updated"):
                    masks = initial.copy()
                    for i in np.flatnonzero(code):
                        rule = rules.loc[stage, method, days[i]]
                        slot = int(method == "updated")
                        t = 14 + 6*((code[i]-1)//3) + slot
                        past = anchor[i, t-3:t]
                        first, last = past[[0, -1], 1:].astype(np.float32).astype(float)
                        node = 0 if slot == 0 else 1 + initial[i]%2
                        lo, hi = actions[node, i, :2]
                        x = [*(last-first), .25*past[-2:, 0].sum(), *last, hi-lo]
                        value = x[FEATURES.index(rule.feature)]
                        apply = (rule.side == "always" or (rule.side == "left" and value <= rule.threshold)
                                 or (rule.side == "right" and value > rule.threshold))
                        if apply:
                            masks[i] = rule.high_first if initial[i]%2 else rule.low_first
                    np.testing.assert_array_equal(masks%2, initial%2)
                    path = dest / f"{stage}_{w}_{method}.npz"
                    with np.load(path) as run:
                        np.testing.assert_array_equal(run["mask"], masks)
                        np.testing.assert_array_equal(run["day"], days)
                        np.testing.assert_array_equal(run["member"], members)
                        trace = run["trace"]
                    np.testing.assert_array_equal(trace, options[masks, np.arange(len(days))])
                    hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {folder}/{path.name}")
                    all_trace[method] = trace
                    idx = np.searchsorted(corrected["masks"], masks)
                    for key in ("carry", "nh4", "water"):
                        a, b = trace, neutral
                        if key != "carry":
                            a = np.concatenate((trace[:, :96], corrected[key][idx, np.arange(len(days))]), axis=1)
                            b = np.concatenate((neutral[:, :96], corrected[f"neutral_{key}"]), axis=1)
                        for end in (95, 120):
                            base = physical(b[:, :end])
                            diff = (physical(a[:, :end]) - base).mean(0)
                            pct = -100*diff[0]/base[:, 0].mean()
                            row = metrics.loc[stage, method, w, key, end]
                            np.testing.assert_allclose([*diff, pct], row[[*FIELDS, "saving_pct"]].to_numpy(float),
                                                       rtol=0, atol=1e-8)
                            assert row.half == (pct>=.5-1e-9 and (diff[1:] <= [1e-9, 1e-9, .05+1e-9]).all())
                            by_method[method, key, end] = diff, pct
            for other in ("anchor", "early"):
                changed = (all_trace["updated"] != all_trace[other]).any(axis=(1, 2))
                for key in ("carry", "nh4", "water"):
                    for end in (95, 120):
                        actual, sa = by_method["updated", key, end]
                        ref, sr = by_method[other, key, end]
                        checks.append(dict(seed=seed, stage=stage, world=w, control=other, correction=key, end=end,
                                           changed_paths=changed.sum(), changed_dates=len(set(days[changed])),
                                           extra_saving_pct=sa-sr, **dict(zip(FIELDS, actual-ref))))
    pd.DataFrame(checks).to_csv(dest / "paired_contrasts.csv", index=False)
    (dest / "trajectories.sha256").write_text("\n".join(hashes) + "\n")
    print(seed, "verified twelve closed-loop runs and measured rule inputs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    a = p.parse_args()
    if a.seed is not None:
        verify(a.root, a.seed)
    else:
        dirs = [a.root / "e441_revise_after_first_flow" / f"s{s}" for s in range(10, 15)]
        pd.concat([pd.read_csv(d / "paired_contrasts.csv") for d in dirs]).to_csv(HERE / "paired_contrasts.csv", index=False)
        (HERE / "trajectories.sha256").write_text("".join((d / "trajectories.sha256").read_text() for d in dirs))
