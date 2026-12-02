"""Paired day-block estimates for switches of the early and late decision rules."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = Path("/home/jio/fcsrl_src/results/e1117")
FITS = (0, 198, 1, 2, 3, 4, 5, 6)
FIELDS = ("air_saved_pct", "nh4", "nh4_minutes", "do_minutes", "end_nh4")
LIMITS = np.array([1., .05, 1860 / 432, 720 / 432])


def passed(values):
    return bool(values[0] >= LIMITS[0] and (values[1:4] <= LIMITS[1:]).all())


def load_period(condition):
    differences, baseline, counts = [], [], []
    for fit in FITS:
        with np.load(OUT / f"{condition}_{fit}.npz") as archive:
            air, nh, do = np.moveaxis(archive["trace"], -1, 0)
            absolute = np.stack([.25 * air.sum(-1), nh.mean(-1), 15 * (nh > 4).sum(-1),
                                 15 * (do > 2).sum(-1), nh[..., -1]], axis=-1)
            labels = list(zip(archive["q"].tolist(), archive["rule"].tolist()))
            assert absolute.shape == (21, 135, 5)
            if differences:
                assert rules == labels and np.array_equal(days, archive["day"])
            else:
                rules, days = labels, archive["day"]
            daily = absolute.reshape(21, 27, 5, 5).mean(2)
            baseline.append(daily[0, :, 0])
            differences.append(daily - daily[:1])
            counts.append(archive["actions"][:, :, 1:].mean(1))
    return rules, np.array(differences), np.array(baseline), np.array(counts)


def summarize(values):
    return values[0], *np.quantile(values[1:], [.025, .975], axis=0)


def main():
    rng = np.random.default_rng(1117)
    draws = ((rng.integers(27, size=(399, 7, 1)) + np.arange(4)) % 27).reshape(399, 28)[:, :27]
    weights = np.stack([np.bincount(d, minlength=27) / 27 for d in [np.arange(27), *draws]])
    summary, comparisons, fit_rows, frequencies = [], [], [], []
    verdict = {}
    for condition in ("held", "dev_raw"):
        rules, daily, base, counts = load_period(condition)
        estimates = np.einsum("bd,rdk->brk", weights, daily[1:].mean(0))
        estimates[:, :, 0] *= -100 / (weights @ base[1:].mean(0))[:, None]
        per_fit = daily.mean(2)
        per_fit[:, :, 0] *= -100 / base.mean(1)[:, None]
        for i, (q, rule) in enumerate(rules):
            point, low, high = summarize(estimates[:, i])
            for f, name in enumerate(FIELDS):
                summary.append((condition, q, rule, name, point[f], low[f], high[f],
                                passed(point), passed(np.r_[low[0], high[1:4]])))
            for j, fit in enumerate(FITS):
                fit_rows.append((condition, fit, q, rule, *per_fit[j, i]))
            frequencies.append((condition, q, rule, *counts[1:, i].mean(0)))
        for q in (25, 50):
            for last in (True, False):
                def policy(rule):
                    key = (q, rule if last else rule[:-1] + "0")
                    return estimates[:, rules.index(key)]
                n, f, nf, fn = map(policy, ("NNNNNN", "FFFFFF", "NFFFFF", "FNNNNN"))
                # Positive means the tested rule saves more air or lowers the endpoint.
                sign = np.array([1., -1., -1., -1., -1.])
                effects = {"total": f - n, "later_F_after_N": nf - n,
                           "first_F_then_N": fn - n, "first_F_then_F": f - nf,
                           "interaction": (f - nf) - (fn - n)}
                for label, effect in effects.items():
                    point, low, high = summarize(effect * sign)
                    for j, field in enumerate(FIELDS):
                        comparisons.append((condition, q, last, label, field, point[j], low[j], high[j]))
                    if (condition, q, last, label) == ("dev_raw", 50, True, "later_F_after_N"):
                        verdict = {"remaining_nh4_gain": point[1], "lo": low[1], "hi": high[1],
                                   "point_at_least_002": bool(point[1] >= .02),
                                   "interval": "at_least_002" if low[1] >= .02 else
                                               "below_002" if high[1] < .02 else "unresolved"}
    cols = ["condition", "q", "rule"]
    pd.DataFrame(summary, columns=[*cols, "metric", "point", "lo", "hi", "point_pass", "interval_pass"]).to_csv(HERE/"summary.csv", index=False)
    pd.DataFrame(comparisons, columns=["condition", "q", "last", "effect", "metric", "point", "lo", "hi"]).to_csv(HERE/"contrasts.csv", index=False)
    pd.DataFrame(fit_rows, columns=["condition", "fit", "q", "rule", *FIELDS]).to_csv(HERE/"fits.csv", index=False)
    pd.DataFrame(frequencies, columns=[*cols, *[f"stage{i}" for i in range(1, 7)]]).to_csv(HERE/"commands.csv", index=False)
    (HERE/"verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")


if __name__ == "__main__":
    main()
