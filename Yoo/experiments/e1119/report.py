"""Date-paired uncertainty for signed and absolute finite pulse responses."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = Path("/home/jio/fcsrl_src/results/e1119")
FITS = (0, 198, 1, 2, 3, 4, 5, 6)
STEPS = (4, 12, 24, 48, 59)
FIELDS = ("nh4_signed", "nh4_abs", "fraction_above_01", "initial_reduction_m3h", "fraction_pulse_delivered")


def calendar_weights(days):
    offsets = (days.astype("datetime64[D]") - np.datetime64(days[0])).astype(int)
    length = offsets[-1] + 1
    starts = np.random.default_rng(1119).integers(length, size=(399, (length + 3) // 4, 1))
    calendar = ((starts + np.arange(4)) % length).reshape(399, -1)[:, :length]
    counts = np.array([np.bincount(draw, minlength=length)[offsets] for draw in calendar])
    assert (counts.sum(1) > 0).all()
    return np.vstack([np.ones(len(days)) / len(days), counts / counts.sum(1, keepdims=True)])


def read(cond):
    rows = []
    for fit in FITS:
        with np.load(OUT / f"{cond}_{fit}.npz") as z:
            t = z["trace"]
            start = int(z["start"])
            if rows:
                np.testing.assert_array_equal(z["day"], days)
                np.testing.assert_array_equal(z["arm"], arms)
            else:
                days, arms = z["day"], z["arm"]
            nh = (t[..., 1] - t[:1, ..., 1])[:, :, start + np.array(STEPS) - 1]
            air = np.broadcast_to((t[:1, :, start, 0] - t[:, :, start, 0])[:, :, None], nh.shape)
            values = np.stack([nh, abs(nh), abs(nh) > .1, air, air > 1e-9], axis=-1)
            rows.append(values.reshape(8, 27, 5, 5, 5).mean(2))
    return arms.tolist(), days, np.array(rows)


def interval(x):
    valid = x[1:][np.isfinite(x[1:])]
    bounds = np.quantile(valid, [.025, .975]) if len(valid) else [np.nan, np.nan]
    return [x[0], *bounds, len(valid)]


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)


def main():
    summary, detail, verdict = [], [], {}
    for cond in ("held", "dev_raw"):
        arms, dates, data = read(cond)
        est = np.einsum("bd,adhk->bahk", calendar_weights(dates), data[1:].mean(0))
        for i, arm in enumerate(arms):
            for j, step in enumerate(STEPS):
                for k, field in enumerate(FIELDS):
                    summary.append([cond, arm, step/4, field, *interval(est[:, i, j, k])])
                for fit, item in zip(FITS, data[:, i, :, j].mean(1)):
                    detail.append([cond, fit, arm, step/4, *item])
        small = est[:, arms.index("small_feedback"), :, 1]
        long_abs = est[:, arms.index("window_guarded"), :, 1]
        signal = est[:, arms.index("window_guarded"), :, 0]
        fixed = est[:, arms.index("small_replay"), :, 1]
        relative = ratio(small, long_abs)
        signal_ratio = ratio(signal, small)
        for field, arr in [("small_to_window_abs", relative), ("signed_window_to_small_abs", signal_ratio),
                           ("replay_to_feedback_abs", ratio(fixed, small))]:
            for j, step in enumerate(STEPS):
                summary.append([cond, "comparison", step/4, field, *interval(arr[:, j])])
        rel = interval(relative[:, -1])
        mag = interval(small[:, -1])
        qualifying = [s/4 for s, value in zip(STEPS, signal_ratio[0]) if np.isfinite(value) and value > 1]
        verdict[cond] = dict(terminal_ratio=rel, terminal_small_abs=mag, ratio_ge_half=bool(rel[0] >= .5),
                             abs_lt_001=bool(mag[0] < .01), latest_ratio_gt_one=max(qualifying, default=None))
    pd.DataFrame(summary, columns=["condition","arm","hours","metric","point","lo","hi","valid"]).to_csv(HERE/"summary.csv", index=False)
    pd.DataFrame(detail, columns=["condition","fit","arm","hours",*FIELDS]).to_csv(HERE/"fits.csv", index=False)
    (HERE/"verdict.json").write_text(json.dumps(verdict, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
