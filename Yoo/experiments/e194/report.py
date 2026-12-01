"""Evaluate harm ranking within each frozen policy and resample dates in pairs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

SCORES = ["delta_v", "hour_risk", "nh"]


def measures(frame, harmed, label):
    pos = harmed.to_numpy()
    days, day_id = np.unique(frame.day, return_inverse=True)
    n = len(days)
    pos_day = np.bincount(day_id[pos], minlength=n)
    neg_day = np.bincount(day_id[~pos], minlength=n)
    row = dict(label=label, n=len(frame), harmful=int(pos.sum()), safe=int((~pos).sum()),
               harmful_dates=int((pos_day > 0).sum()), safe_dates=int((neg_day > 0).sum()))
    row["enough"] = min(row["harmful"], row["safe"]) >= 30 and min(row["harmful_dates"], row["safe_dates"]) >= 10
    if pos.all() or not pos.any():
        return dict(row, passed=False)
    draws = np.random.default_rng(194).multinomial(n, np.full(n, 1/n), size=1000)
    denom = (draws @ pos_day) * (draws @ neg_day)
    weights = draws[denom > 0]
    boot = {}
    for name in SCORES:
        score = frame[name].to_numpy()
        row["auc_"+name] = roc_auc_score(pos, score)
        # A lower score permits a cut. Failed and safe cuts tied at a score move together.
        miss, allow, _ = roc_curve(~pos, -score, drop_intermediate=False)
        row["allow_"+name] = float(allow[miss <= .1].max())
        lhs = score[pos, None]
        rhs = score[None, ~pos]
        wins = (lhs > rhs).astype(float) + .5 * (lhs == rhs)
        index = day_id[pos, None] * n + day_id[None, ~pos]
        by_day = np.bincount(index.ravel(), weights=wins.ravel(), minlength=n*n).reshape(n, n)
        np.testing.assert_allclose(by_day.sum() / (pos.sum() * (~pos).sum()), row["auc_"+name])
        boot[name] = ((weights @ by_day) * weights).sum(axis=1) / denom[denom > 0]
    for name in SCORES[1:]:
        lo, hi = np.quantile(boot["delta_v"]-boot[name], [.025, .975])
        row["auc_lo_vs_"+name], row["auc_hi_vs_"+name] = lo, hi
    row["passed"] = row["enough"] and all(
        row["auc_delta_v"] >= row["auc_"+name]+.05 and row["allow_delta_v"] > row["allow_"+name]
        for name in SCORES[1:])
    return row


def report(raw, out):
    rows = []
    for p in (108, 148):
        for s in range(10, 15):
            f = pd.read_csv(raw / f"p{p}_s{s}.csv.gz", float_precision="round_trip")
            assert not f.episode.duplicated().any() and np.isfinite(f[SCORES]).all().all()
            labels = dict(primary=(f.air_m3_day > 1) | (f.nh4_min_day > 0),
                          small_air=(f.air_m3_day > 1e-6) | (f.nh4_min_day > 0),
                          quality=(f.nh4_min_day > 0) | (f.do_min_day > 0),
                          sum_quality=f.nh4_min_day + f.do_min_day > 0)
            improved = ((f.air_m3_day < -1e-6) & (f.nh4_min_day <= 0) & (f.do_min_day <= 0)).sum()
            for label, harmed in labels.items():
                rows.append(dict(prefix=p, seed=s, joint=int(improved), **measures(f, harmed, label)))
    result = pd.DataFrame(rows)
    result.to_csv(out / "scores.csv", index=False)
    for key, group in result.groupby(["label","prefix"]):
        print(key, group[["n","harmful","enough","passed"]].sum().to_dict(),
              group.filter(regex="^(auc|allow)_(delta_v|hour_risk|nh)$").mean().round(3).to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.raw, args.out)
