"""Compare realized reachability and discounted duration targets within clock windows."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/jio/fcsrl_src/results")
OUT = Path(os.environ.get("E1179_OUT", HERE))
spec = importlib.util.spec_from_file_location("calendar_stats", HERE.parent / "e1121/report.py")
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


def targets(events):
    discounted = events * (0.9 ** np.arange(events.shape[-1]))
    peak = discounted.max(axis=-1)
    total = discounted.sum(axis=-1)
    recursive = np.zeros_like(peak)
    accumulated = np.zeros_like(total)
    for step in np.moveaxis(events, -1, 0)[::-1]:
        recursive = np.maximum(step, 0.9 * recursive)
        accumulated = step + 0.9 * accumulated
    np.testing.assert_allclose(peak, recursive, atol=1e-12)
    np.testing.assert_allclose(total, accumulated, atol=1e-12)
    return peak, total


def compare(events, weights, positive_only):
    counts = events.sum(axis=-1)
    peak, total = targets(events)
    left, right = np.triu_indices(len(events), 1)
    count_delta = counts[left] - counts[right]
    eligible = count_delta != 0
    if positive_only:
        eligible &= (counts[left] > 0) & (counts[right] > 0)
    pair, slot = np.where(eligible)
    i, j = left[pair], right[pair]
    direction = np.sign(count_delta[pair, slot])
    assert ((counts[i, slot] - counts[j, slot]) * direction > 0).all()
    pair_weight = weights[:, i] * weights[:, j]
    denom = pair_weight.sum(1)
    rows = {"pairs": len(i), "days": len(np.unique(np.r_[i, j])),
            "positive_windows": int((counts > 0).sum())}
    scores = {}
    for label, values in [("max", peak), ("sum", total)]:
        diff = (values[i, slot] - values[j, slot]) * direction
        tied = abs(diff) < 1e-12
        correct = (diff > 1e-12).astype(float) + 0.5 * tied
        rows[label + "_ties"] = int(tied.sum())
        rows[label + "_reversed"] = int((diff < -1e-12).sum())
        scores[label] = np.divide(100 * (pair_weight @ correct), denom,
                                  out=np.full_like(denom, np.nan), where=denom > 0)
        rows[label + "_accuracy"] = scores[label][0]
    gain = scores["sum"] - scores["max"]
    draws = gain[1:][np.isfinite(gain[1:])]
    rows["gain_pp"] = gain[0]
    rows["lo"], rows["hi"] = np.percentile(draws, [2.5, 97.5]) if len(draws) else [np.nan] * 2
    rows["draws"] = len(draws)
    if rows["days"] < 8 or len(draws) < 380:
        rows["classification"] = "insufficient"
    else:
        rows["classification"] = "met" if gain[0] >= 10 and rows["lo"] > 0 else "below"
    return rows


def main():
    with np.load(ROOT / "e1122/train_0.npz") as data:
        days, states = data["day"], data["state"]
    assert states.shape == (81, 96, 5) and np.isfinite(states).all()
    assert (np.diff(days.astype("datetime64[D]")) > np.timedelta64(0, "D")).all()
    weights = stats.weights(days)
    rows, windows = [], []
    for name, flags in [("NH4", states[..., 0] > 4), ("DO", states[..., 2:].max(-1) > 2)]:
        events = flags.reshape(81, 8, 12)
        peak, total = targets(events)
        for day, block in enumerate(events):
            for slot, flags_slot in enumerate(block):
                windows.append([name, days[day], slot, 15 * flags_slot.sum(), peak[day, slot],
                                total[day, slot], "".join(str(int(flag)) for flag in flags_slot)])
        for mode in ("both_positive", "all_unequal"):
            rows.append({"outcome": name, "pairs_used": mode,
                         **compare(events, weights, mode == "both_positive")})
    OUT.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(windows, columns=["outcome", "day", "slot", "minutes", "max", "sum", "sequence"]
                 ).to_csv(OUT / "windows.csv", index=False)


if __name__ == "__main__":
    main()
