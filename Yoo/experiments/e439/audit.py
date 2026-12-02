"""Reconstruct learned choices and score paired sensor and fixed trajectories in physical units."""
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
MEASURES = ("air", "nh", "do", "mean_nh4")


def verify(root, seed):
    folder = f"s{seed}"
    dest = root / "e439_direct_flow_rule" / folder
    rules = pd.read_csv(dest / "rules.csv", keep_default_na=False, float_precision="round_trip").set_index(["stage", "method", "day"])
    scores = pd.read_csv(dest / "metrics.csv").set_index(["stage", "method", "world", "correction", "end"])
    choices = pd.read_csv(dest / "choices.csv").set_index(["stage", "method", "world", "day", "member"])
    all_days = []
    for path in (root / "e422_frozen_flow_branches" / folder / "raw").glob("batch_*.npz"):
        with np.load(path) as z:
            all_days.extend(z["day"].astype("datetime64[D]"))
    calendar = np.unique(all_days)
    assert len(calendar) == 83
    paired, hashes = [], []
    for stage in ("fit", "check"):
        for world in ("raw", "refit"):
            with np.load(root / "e325_overnight" / folder / stage / world / "neutral.npz") as base:
                neutral = np.stack([base[k] for k in ("air", "nh4", "max_do")], axis=-1)
                days, members = base["day"], base["member"]
            with np.load(root / "e416_four_flow_choices" / folder / f"{stage}_{world}.npz") as data:
                code, options, actions = data["code"], data["paths"], data["actions"]
                np.testing.assert_array_equal(data["day"], days)
            tr = options[0]
            valid = np.flatnonzero(code)
            features = np.zeros((len(days), len(FEATURES)))
            for i in valid:
                t = 14 + 6*((code[i]-1)//3)
                first, last = tr[i, [t-3, t-1], 1:].astype(np.float32).astype(float)
                left, right = actions[0, i, :2]
                features[i] = [*(last-first), .25*tr[i, t-2:t, 0].sum(), *last, right-left]
            dates = days.astype("datetime64[D]")
            overlap = np.unique(np.r_[dates-1, dates, dates+1])
            with np.load(root / "e438_robust_flow_allocation" / folder / f"{stage}_{world}.npz") as corrections:
                delta, plans, live = {}, {}, {}
                for method in ("fixed", "sensor"):
                    masks = np.zeros(len(days), int)
                    for i in range(len(days)):
                        rule = rules.loc[stage, method, days[i]]
                        past = calendar[(calendar + 1 < dates[i]) & ~np.isin(calendar, overlap)]
                        assert rule.n_dates == len(past) and rule["last"] == (str(past[-1]) if len(past) else "")
                        if code[i]:
                            take_left = rule.feature == "constant" or features[i, FEATURES.index(rule.feature)] <= rule.threshold
                            masks[i] = rule.left if take_left else rule.right
                        assert masks[i] == choices.loc[stage, method, world, days[i], members[i]]["mask"]
                    path = dest / f"{stage}_{world}_{method}.npz"
                    with np.load(path) as f:
                        np.testing.assert_array_equal(f["mask"], masks)
                        trace = f["trace"]
                    np.testing.assert_array_equal(trace, options[masks, np.arange(len(days))])
                    hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {folder}/{path.name}")
                    plans[method], live[method] = masks, trace
                    ix = np.searchsorted(corrections["masks"], masks)
                    for c in ("carry", "nh4", "water"):
                        a, b = trace, neutral
                        if c != "carry":
                            a = np.concatenate((trace[:, :96], corrections[c][ix, np.arange(len(ix))]), axis=1)
                            b = np.concatenate((neutral[:, :96], corrections[f"neutral_{c}"]), axis=1)
                        for end in (95, 120):
                            base = physical(b[:, :end])
                            d = (physical(a[:, :end]) - base).mean(axis=0)
                            saving = -100*d[0]/base[:, 0].mean()
                            row = scores.loc[stage, method, world, c, end]
                            np.testing.assert_allclose([*d, saving], row[[*MEASURES, "saving_pct"]].to_numpy(float), atol=1e-8, rtol=0)
                            assert row.half == (saving >= .5-1e-9 and (d[1:] <= [1e-9, 1e-9, .05+1e-9]).all())
                            delta[method, c, end] = (d, saving)
                changed = plans["sensor"] != plans["fixed"]
                different = (live["sensor"] != live["fixed"]).any(axis=(1, 2))
                assert not (different & ~changed).any()
                for c in ("carry", "nh4", "water"):
                    for end in (95, 120):
                        a, s = delta["sensor", c, end]
                        b, t = delta["fixed", c, end]
                        paired.append(dict(seed=seed, stage=stage, world=world, correction=c, end=end,
                                           changed_orders=int(changed.sum()), changed_paths=int(different.sum()),
                                           changed_dates=len(set(days[different])), extra_saving_pct=s-t,
                                           **dict(zip(MEASURES, a-b))))
    pd.DataFrame(paired).to_csv(dest / "paired_contrasts.csv", index=False)
    (dest / "trajectories.sha256").write_text("\n".join(hashes) + "\n")
    print(seed, "verified date filters, exported rules, eight runs and every boundary", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    a = p.parse_args()
    if a.seed is not None:
        verify(a.root, a.seed)
    else:
        dirs = [a.root / "e439_direct_flow_rule" / f"s{s}" for s in range(10, 15)]
        pd.concat([pd.read_csv(d/"paired_contrasts.csv") for d in dirs]).to_csv(HERE/"paired_contrasts.csv", index=False)
        (HERE/"trajectories.sha256").write_text("".join((d/"trajectories.sha256").read_text() for d in dirs))
