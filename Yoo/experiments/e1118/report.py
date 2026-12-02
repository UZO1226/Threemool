"""Quantify the last-window effect and test the neutral carry calibration."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = Path("/home/jio/fcsrl_src/results/e1118")
FITS = (0, 198, 1, 2, 3, 4, 5, 6)
FIELDS = ("initial_air", "follow_air", "bridge_air", "nh4", "second_nh4",
          "nh4_minutes", "do_minutes", "signed_restart", "abs_restart")


def load(condition):
    result = []
    for fit in FITS:
        with np.load(OUT / f"{condition}_{fit}.npz") as z:
            air, nh, do = np.moveaxis(z["trace"], -1, 0)
            second = nh[:, :, 96:].mean(-1)
            gap = second - z["restart"][..., 1].mean(-1)
            values = np.stack([air[:, :, :95].sum(-1) / 4, air[:, :, 95:].sum(-1) / 4,
                               air[:, :, 95] / 4, nh.mean(-1), second,
                               7.5 * (nh > 4).sum(-1), 7.5 * (do > 2).sum(-1), gap, abs(gap)], axis=-1)
            keys = list(zip(z["q"].tolist(), z["rule"].tolist()))
            if result:
                np.testing.assert_array_equal(dates, z["first"])
                assert keys == labels
            else:
                labels, dates = keys, z["first"]
            result.append(values.reshape(9, len(dates), 5, len(FIELDS)).mean(2))
    return labels, dates, np.stack(result)


def weights(dates):
    offset = (dates.astype("datetime64[D]") - np.datetime64(dates[0])).astype(int)
    length = offset[-1] + 1
    rng = np.random.default_rng(1118)
    starts = rng.integers(length, size=(399, (length + 3) // 4, 1))
    draws = ((starts + np.arange(4)) % length).reshape(399, -1)[:, :length]
    counts = np.stack([np.bincount(d, minlength=length)[offset] for d in draws])
    assert (counts.sum(1) > 0).all()
    return np.vstack([np.ones(len(dates)) / len(dates), counts / counts.sum(1, keepdims=True)])


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)


def interval(series):
    valid = series[1:][np.isfinite(series[1:])]
    bounds = np.quantile(valid, [.025, .975]) if len(valid) else [np.nan, np.nan]
    return (series[0], *bounds, len(valid))


def main():
    records, per_fit, verdict = [], [], {}
    for condition in ("held", "dev_raw"):
        labels, dates, data = load(condition)
        day_weights = weights(dates)
        estimates = np.einsum("bd,rdk->brk", day_weights, data[1:].mean(0))
        for ix, fit in enumerate(FITS):
            for (q, rule), row in zip(labels, data[ix].mean(1)):
                per_fit.append([condition, fit, q, rule, *row])

        def save(q, rule, metric, series):
            records.append([condition, q, rule, metric, *interval(series)])

        base = estimates[:, 0]
        b_air = base[:, 0] + base[:, 1]
        for ix, field in [(7, "signed_restart"), (8, "abs_restart")]:
            save(0, "neutral", field, base[:, ix])
        validity = bool(base[0, 8] <= .030)
        condition_verdict = {"pairs": len(dates), "validity_pass": validity,
                             "neutral_mae": base[0, 8], "rules": {}}
        for i, (q, rule) in enumerate(labels[1:], start=1):
            v = estimates[:, i]
            diff = v - base
            saved = -diff[:, :2].sum(1)
            policy = [100 * saved / b_air, diff[:, 3], diff[:, 5], diff[:, 6]]
            for name, series in zip(("two_day_air_pct", "nh4", "nh4_min_day", "do_min_day"), policy):
                save(q, rule, name, series)
            save(q, rule, "air_pct_initial_denominator", 100 * saved / base[:, 0])
            lower_air = interval(policy[0])[1]
            uppers = np.array([interval(series)[2] for series in policy[1:]])
            limits = np.array([.05, 1860 / 432, 720 / 432])
            point_pass = bool(policy[0][0] >= 1 and (np.array([s[0] for s in policy[1:]]) <= limits).all())
            row = {"point_pass_descriptive": point_pass,
                   "interval_pass_descriptive": bool(lower_air >= 1 and (uppers <= limits).all())}
            if rule[-1] != "0":
                without = estimates[:, labels.index((q, rule[:-1] + "0"))]
                initial = without[:, 0] - v[:, 0]
                follow = v[:, 1] - without[:, 1]
                repay = ratio(follow, initial)
                second_nh = v[:, 4] - without[:, 4]
                for name, series in [("initial_saved_m3", initial), ("follow_added_m3", follow),
                                     ("bridge_added_m3", v[:, 2] - without[:, 2]),
                                     ("repay_fraction", repay), ("second_nh4_added", second_nh)]:
                    save(q, rule, name, series)
                row["repayment"] = ("withheld" if not validity or not np.isfinite(repay[0]) else
                                    "large" if repay[0] >= .5 else
                                    "small" if repay[0] < .2 and second_nh[0] < .005 else "intermediate")
            condition_verdict["rules"][str(q) + rule] = row
        for q in (25, 50):
            vi, ni = (labels.index((q, letter * 6)) for letter in "FN")
            extra = (estimates[:, ni, :2] - estimates[:, vi, :2]).sum(1)
            save(q, "F_vs_N", "two_day_air_difference_pp", 100 * extra / b_air)
            save(q, "F_vs_N", "initial_denominator_difference_pp", 100 * extra / base[:, 0])
        verdict[condition] = condition_verdict
    pd.DataFrame(records, columns=["condition","q","rule","metric","point","lo","hi","valid"]).to_csv(HERE/"summary.csv", index=False)
    pd.DataFrame(per_fit, columns=["condition","fit","q","rule",*FIELDS]).to_csv(HERE/"fits.csv", index=False)
    (HERE/"verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")


if __name__ == "__main__":
    main()
