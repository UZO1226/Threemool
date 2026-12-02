"""Score online decisions with the original paired check paths and verify the historical control."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e382"))
from weighted import value

METHODS = ("history", "six", "day")


def report(root, seeds, out, *, project_name="e388_day_forecast"):
    results, choices, errors = [], [], []
    baseline = pd.read_csv(HERE.parent / "e386" / "decisions.csv").query("arm=='estimated'")
    baseline = baseline.set_index(["seed", "world", "day", "member"])
    for seed in seeds:
        with np.load(root / "e324_interleaved_starts" / f"s{seed}" / "rules_check.npz") as frozen:
            dates = frozen["training_days"][:-1]
        x, y, scale, use = value.training(root, seed, dates)
        for k, world in enumerate(value.WORLDS):
            day, member, code, arms = value.directions.load(root, seed, "check", world)
            starts = np.where(code, 6 * ((code - 1) // 3) + 12, 120)
            keys = [(seed, world, d, m) for d, m in zip(day, member)]
            src = root / project_name / f"s{seed}" / (world + ".npz")
            with np.load(src) as data:
                for v, name in zip((day, member, code), ("day", "member", "code")):
                    np.testing.assert_array_equal(v, data[name])
                picks, projection, replay = (data[n] for n in ("picks", "projections", "trace"))
            np.testing.assert_array_equal(np.asarray(value.NAMES)[picks[:, 0]], baseline.loc[keys, "choice"])
            assert np.all(picks[code == 0] == 0)
            actual_day = np.stack([value.physical(arms[a], 95)[:, 0] for a in value.NAMES], axis=1)
            actual_day -= actual_day[:, :1].copy()
            time = np.arange(95)[None, :]
            trial_mask = (time >= starts[:, None]) & (time < starts[:, None] + 6)
            after_mask = time >= starts[:, None] + 6
            def zone_delta(mask):
                volumes = np.column_stack([np.where(mask, arms[a][:, :95, 0], 0.).sum(1) * .25
                                           for a in value.NAMES])
                return volumes - volumes[:, :1]
            actual_trial, actual_after = zone_delta(trial_mask), zone_delta(after_mask)
            np.testing.assert_allclose(actual_trial + actual_after, actual_day, atol=1e-8, rtol=0)
            query = value.features(arms["off"], starts)[:, use] / scale[use]
            for i in np.flatnonzero(code):
                h = value.estimate(x[k], y[k], query[i], True)[:, 0, 0]
                for a, action in enumerate(value.NAMES[1:], 1):
                    row = dict(seed=seed, world=world, day=day[i], member=member[i], action=action,
                               actual=actual_day[i, a], actual_trial=actual_trial[i, a],
                               actual_after=actual_after[i, a], history=h[a]-h[0],
                               six=projection[i, a, 0]-projection[i, 0, 0],
                               day_forecast=projection[i, a, 1]-projection[i, 0, 1])
                    errors.append(row)
            for j, method in enumerate(METHODS):
                key = dict(seed=seed, world=world, method=method)
                selected = np.stack([arms[value.NAMES[a]][i] for i, a in enumerate(picks[:, j])])
                if method == "day":
                    np.testing.assert_array_equal(selected, replay)
                choices.extend(dict(**key, day=d, member=m, choice=value.NAMES[a])
                               for d, m, a in zip(day, member, picks[:, j]))
                for end in (95, 120):
                    ref = value.physical(arms["off"], end)
                    diff = value.physical(selected, end) - ref
                    mean = diff.mean(0)
                    pct = -100 * mean[0] / ref[:, 0].mean()
                    safe = (mean[1:] <= [0., 0., .05]).all()
                    results.append(dict(**key, end=end, saving_pct=pct, safe=safe, half=safe and pct >= .5,
                                        hurt_water=(diff[:, 1:] > [0., 0., .05]).any(axis=1).sum(),
                                        **dict(zip(value.directions.old.scores.MEASURES, mean))))
    metrics = pd.DataFrame(results)
    reference = pd.read_csv(HERE.parent / "e386" / "metrics.csv").query("arm=='estimated' and seed in @seeds")
    keys = ["seed", "world", "end"]
    check = metrics.query("method=='history'").drop(columns="method").set_index(keys).sort_index()
    pd.testing.assert_frame_equal(check, reference.drop(columns="arm").set_index(keys).sort_index()[check.columns],
                                  atol=1e-8, rtol=0)
    metrics.to_csv(out / "metrics.csv", index=False)
    metrics.groupby(["method", "seed"]).half.all().to_csv(out / "by_seed.csv")
    pd.DataFrame(choices).to_csv(out / "decisions.csv", index=False)
    pd.DataFrame(errors).to_csv(out / "forecast_errors.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(10, 15), default=list(range(10, 15)))
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    if args.out.resolve() == HERE and sorted(args.seeds) != list(range(10, 15)):
        parser.error("Canonical results require every seed")
    args.out.mkdir(parents=True, exist_ok=True)
    report(args.root, args.seeds, args.out)
