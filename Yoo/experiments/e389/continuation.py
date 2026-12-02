"""Calibrate and replay a paired estimate of daytime air after the 90-minute release."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e388"))
import forecast_day as online
sys.path.insert(0, str(HERE.parent / "e387"))
from phase_value import training_phases

value, weighted, pi = online.value, online.weighted, online.pi
PROJECT = "e389_learned_continuation"
METHODS = ("zero", "full", "calibrated")


def calibrate(x, tail, days):
    """Fit one coefficient on out-of-week estimates. The same starting state queries both worlds."""
    days = pd.DatetimeIndex(pd.to_datetime(list(map(str, days))))
    weeks = days.normalize() - pd.to_timedelta(days.dayofweek, unit="D")
    forecasts, truths = [], []
    for monday in weeks.unique():
        test = weeks == monday
        train = ((days + pd.Timedelta(days=1) < monday) | (days >= monday + pd.Timedelta(days=7)))
        assert not (test & train).any() and train.any()
        scale = x[:, train].reshape(-1, x.shape[-1]).std(0)
        use = scale > 0
        assert use.any()
        inputs = x[..., use] / scale[use]
        for i in np.flatnonzero(test):
            for m in range(x.shape[2]):
                for query in inputs[:, i, m]:
                    for k in range(len(x)):
                        v = value.estimate(inputs[k, train], tail[k, train], query, True)
                        forecasts.append(v[1:, 0, 0])
                        truths.append(tail[k, i, m, 1:, 0, 0])
    h, y = np.stack(forecasts), np.stack(truths)
    assert h.shape == (len(days) * x.shape[2] * len(x)**2, 3)
    denom = np.square(h).sum()
    weight = np.clip((h*y).sum()/denom, 0., 1.) if denom else 0.
    rmse = [np.sqrt(np.square(w*h - y).mean()) for w in (0., 1., weight)]
    assert rmse[-1] <= min(rmse[:2]) + 1e-8
    return weight, dict(n_days=len(days), n_weeks=len(weeks.unique()), n_pairs=h.size,
                        weight=weight, rmse_zero=rmse[0], rmse_full=rmse[1], rmse_calibrated=rmse[2])


def learn(root, seed):
    with np.load(root / "e324_interleaved_starts" / f"s{seed}" / "rules_check.npz") as schedule:
        dates = schedule["training_days"][:-1]
    x, y, scale, use = value.training(root, seed, dates)
    parts = training_phases(root, seed, dates, y)
    after = parts[..., 2] - parts[:, :, :, :1, 2]
    tail = after[..., None, None]
    days = []
    for d in dates:
        with np.load(root / "e380_action_values" / f"s{seed}" / "raw" / (d+".npz")) as f:
            if f["code"][0]:
                days.append(d)
    factor, calibration = calibrate(x, tail, days)
    gain, mask, denom = weighted.training_scores(root, seed, dates)
    prices, _, _ = weighted.prices(gain, mask)
    return x, y, scale, use, tail, factor, calibration, denom, prices


def run(root, seed):
    study = pi.HistoricalStudy(seed, root / PROJECT)
    x, y, scale, use, tail, weight, calibration, denom, prices = learn(root, seed)
    pd.DataFrame([dict(seed=seed, **calibration)]).to_csv(study.out / "calibration.csv", index=False)
    observer = online.project.quality.observer(root)
    guard = pi.recovery_brake(study.forecast)
    for world in value.WORLDS:
        dest = study.out / (world+".npz")
        if dest.exists():
            continue
        day, member, codes, arms = value.directions.load(root, seed, "check", world)
        starts = np.where(codes, 6*((codes-1)//3)+12, 120)
        env = study.envs[world]
        picks = np.zeros((len(day), 3), int)
        visits = np.zeros(len(day), int)
        trial = np.zeros((len(day), 4))
        def switch(t, obs, log, base, goal, candidate, available):
            rows = np.flatnonzero(starts == t)
            if len(rows):
                assert t == env.t < 95
                move = np.where(available[rows], candidate[rows]-base[rows], 0.)
                first = base[rows, None] + np.column_stack((np.zeros(len(rows)), np.minimum(move, 0.),
                                                           np.maximum(move, 0.), move))
                trial[rows] = online.forecast(study.agent, observer, guard, obs[rows], env.x["exo"][rows, t],
                                              env.x["frac"][rows, t], env.prev_zone[rows], first,
                                              min(6, 95-t))[..., 0]
                query = online.observed_query(t, rows, obs, log)[:, use]/scale[use]
                for i, q in zip(rows, query):
                    historical = np.stack([value.estimate(s, c, q, True) for s, c in zip(x, y)])
                    after = np.stack([value.estimate(s, c, q, True)[:, 0, 0] for s, c in zip(x, tail)])
                    day_est = historical[:, :, 0, 0] - historical[:, :1, 0, 0]
                    for j, factor in enumerate((0., 1., weight)):
                        new_day = trial[i] - trial[i, 0] + factor * after
                        table = historical.copy()
                        table[..., 0] += (new_day-day_est)[..., None]
                        picks[i, j] = weighted.choose(table, denom, prices)["learned"]
                visits[rows] += 1
            action = picks[:, 2]
            authorized = (((action & 1)>0) & (candidate < base)) | (((action & 2)>0) & (candidate > base))
            return (starts<=t) & (t<starts+6) & authorized
        trace, _ = pi.simulate(study, world, study.dates["check"], codes, "both", initial_pulse=False,
                               recovery_switch=switch)
        np.testing.assert_array_equal(visits, (codes>0).astype(int))
        with np.load(root / online.PROJECT / f"s{seed}" / (world+".npz")) as previous:
            for name, data in (("day", day), ("member", member), ("code", codes)):
                np.testing.assert_array_equal(previous[name], data)
            np.testing.assert_array_equal(trial, previous["projections"][..., 0])
            np.testing.assert_array_equal(picks[:, 0], previous["picks"][:, 1])
        np.testing.assert_array_equal(trace, np.stack([arms[value.NAMES[a]][i] for i, a in enumerate(picks[:, 2])]))
        pi.publish(dest, day=day, member=member, code=codes, picks=picks, trace=trace)
        print(seed, world, "verified", weight, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=range(10, 15))
    args = p.parse_args()
    run(args.root, args.seed)
