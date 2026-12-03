"""Reconstruct forecasts, the matched control and physical metrics independently."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = ["seed", "stage", "world"]
FIELDS = ["air", "nh", "do", "mean_nh"]


def check_forecasts(f):
    history = pd.read_csv(HERE.parent/"e632/decisions.csv")
    first_check = pd.Timestamp(history.loc[history.stage == "check", "day"].min())
    signals = ["nh_level", "do_level", "nh_change", "do_change", "last_volume", "extra", "remaining"]
    for cutoff, g in f.groupby("cutoff"):
        boundary = pd.Timestamp(cutoff)
        d = pd.to_datetime(g.day.where(g.stage == "fit", first_check.date().isoformat()))
        assert ((d - pd.to_timedelta(d.dt.weekday, unit="D")) == boundary).all()
        train = f[(f.stage == "fit") & (pd.to_datetime(f.day) < boundary-pd.Timedelta(days=1))]
        enough = all(train[train.world == w].day.nunique() >= 2 for w in ("raw", "refit"))
        for world in ("raw", "refit"):
            src = train[train.world == world]
            assert (g[f"dates_{world}"] == src.day.nunique()).all()
            for end in (95, 120):
                avg = estimate = g.extra.to_numpy()
                if enough:
                    counts = src.day.value_counts()
                    w = 1 / (src.day.map(counts).to_numpy() * len(counts))
                    x = src[signals].to_numpy()
                    y = src[f"future{end}"].to_numpy()
                    center = np.average(x, axis=0, weights=w)
                    scale = np.sqrt(np.average((x-center)**2, axis=0, weights=w))
                    scale[scale < 1e-8] = 1
                    z = (x-center)/scale
                    intercept = np.average(y, weights=w)
                    weight = np.linalg.solve(z.T @ (w[:, None]*z) + .1*np.eye(len(signals)),
                                             z.T @ (w*(y-intercept)))
                    avg = avg + intercept
                    estimate = avg + (g[signals].to_numpy()-center) @ (weight/scale)
                for name, output in (("mean", avg), ("ridge", estimate)):
                    expected = np.where(g.remaining+end > 95, output, 0)
                    np.testing.assert_allclose(expected, g[f"{name}_{world}_{end}"], atol=1e-7, rtol=0)
    for method, estimator, ends in (("joint", "ridge", (95, 120)), ("constant", "mean", (95, 120)),
                                   ("morning", "ridge", (120,))):
        limits = [f[f"{estimator}_{w}_{end}"] for w in ("raw", "refit") for end in ends]
        np.testing.assert_array_equal(f[method], np.max(limits, axis=0) < 0)


def physical(path, end):
    air, nh, do = path[:end].T
    return np.array([np.sum(air)*.25, np.count_nonzero(nh>4)*15,
                     np.count_nonzero(do>2)*15, np.mean(nh)])


def check_metrics(root, predictions):
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(KEY + ["method", "end"])
    previous = pd.read_csv(HERE.parent/"e634/metrics.csv").set_index(KEY + ["method", "end"])
    pairs = pd.read_csv(HERE.parent/"e634/pairs.csv").set_index(KEY+["day", "member"])
    assert len(predictions) == len(pairs) and not predictions.duplicated(KEY+["day", "member"]).any()
    assert len(metrics) == 320 and metrics.index.is_unique
    for key in metrics.index.droplevel(["method", "end"]).unique():
        seed, stage, world = key
        group = predictions.query("seed==@seed and stage==@stage and world==@world")
        with np.load(root/"e624_ranked_recovery_branches"/f"s{seed}"/f"{stage}_{world}.npz") as file:
            day, member = file["day"], file["member"]
            traces, neutral = file["original"], file["neutral"]
        lookup = {(d, m): i for i, (d, m) in enumerate(zip(day, member))}
        for end in (95, 120):
            base = np.mean([physical(path, end)[0] for path in neutral])
            for method in ("joint", "matched", "constant", "morning"):
                delta = previous.loc[(*key, "low", end), FIELDS].to_numpy(float).copy()
                for _, peers in group.groupby(["day", "prefix"]):
                    p = peers.joint.sum() / len(peers)
                    for row in peers.itertuples():
                        i = lookup[row.day, row.member]
                        pair = pairs.loc[(*key, row.day, row.member)]
                        t = int(pair.step)
                        high, low = traces[int(pair.high_rank), i], traces[int(pair.low_rank), i]
                        actual = physical(high, end) - physical(low, end)
                        np.testing.assert_allclose(actual[0], getattr(row, f"total{end}"), atol=1e-8, rtol=0)
                        np.testing.assert_allclose([*high[t-1, 1:], *(high[t-1, 1:]-high[t-2, 1:]),
                                                    high[t-1, 0]*.25, (high[t, 0]-low[t, 0])*.25, 95-t],
                                                   [row.nh_level, row.do_level, row.nh_change, row.do_change,
                                                    row.last_volume, row.extra, row.remaining], atol=1e-10, rtol=0)
                        delta += actual * (p if method == "matched" else getattr(row, method)) / len(day)
                saving = -100*delta[0]/base
                result = metrics.loc[(*key, method, end)]
                np.testing.assert_allclose(np.r_[delta, saving], result[FIELDS+["saving"]].to_numpy(float),
                                           atol=1e-8, rtol=0)
                assert result.half == (saving >= .5-1e-9 and (delta[1:] <= np.array([0, 0, .05])+1e-9).all())
    print(f"Verified {len(predictions)} paired forecasts, time cutoffs and both physical endpoints.")


def summarize(f):
    rows = []
    for stage, g in f.groupby("stage"):
        for end in (95, 120):
            y = g[f"total{end}"]
            instant = np.where(g.remaining+end > 95, g.extra, 0)
            for method in ("instant", "mean", "ridge"):
                pred = instant if method == "instant" else np.where(g.world == "raw", g[f"{method}_raw_{end}"],
                                                                    g[f"{method}_refit_{end}"])
                rows.append(dict(stage=stage, end=end, method=method, n=len(g),
                                 actual_high_better=(y<0).sum(), predicted_high_better=(pred<0).sum(),
                                 correct_high=((y<0) & (pred<0)).sum(), mae_m3=np.mean(abs(pred-y))))
    pd.DataFrame(rows).to_csv(HERE/"errors.csv", index=False)


if __name__ == "__main__":
    frame = pd.read_csv(HERE/"predictions.csv")
    check_forecasts(frame)
    check_metrics(Path(sys.argv[1]), frame)
    summarize(frame)
