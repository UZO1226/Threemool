"""Replace one daytime segment in the paired four-action air cost model."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e386"))
from overnight_volume import value, weighted
from collect import PROJECT, split_volume


def training_phases(root, seed, dates, totals):
    worlds = []
    for k, world in enumerate(value.WORLDS):
        records = []
        for day in dates:
            with np.load(root / PROJECT / f"s{seed}" / world / (day + ".npz")) as data:
                np.testing.assert_array_equal(data["day"], [day] * 5)
                np.testing.assert_array_equal(data["member"], np.arange(5))
                if data["code"][0]:
                    records.append(data["volume"].swapaxes(0, 1))
        phases = np.stack(records)
        np.testing.assert_allclose(phases.sum(-1), totals[k, ..., 0, 0], atol=1e-8, rtol=0)
        worlds.append(phases)
    return np.stack(worlds)


def run(root, seeds, out):
    results, records, errors = [], [], []
    for seed in seeds:
        with np.load(root / "e324_interleaved_starts" / f"s{seed}" / "rules_check.npz") as rules:
            dates = rules["training_days"][:-1]
        x, y, scale, use = value.training(root, seed, dates)
        phases = training_phases(root, seed, dates, y)
        gain, admitted, base = weighted.training_scores(root, seed, dates)
        weights, _, _ = weighted.prices(gain, admitted)
        worlds = [value.directions.load(root, seed, "check", w) for w in value.WORLDS]
        day, member, code, _ = worlds[0]
        start = np.where(code > 0, 6 * ((code - 1) // 3) + 12, 120)
        measured, daily_totals = [], []
        for d, m, c, arms in worlds:
            for a, b in zip((day, member, code), (d, m, c)):
                np.testing.assert_array_equal(a, b)
            measured.append(np.stack([split_volume(arms[name], c) for name in value.NAMES]))
            daily_totals.append(np.stack([value.physical(arms[name], 95)[:, 0] for name in value.NAMES]))
        daily_totals = np.stack(daily_totals)
        measured = np.stack(measured)
        actual = measured - measured[:, :1]
        assert np.all(actual[..., 0] == 0)
        for k, world in enumerate(value.WORLDS):
            arms = worlds[k][3]
            query = value.features(arms["off"], start)[:, use] / scale[use]
            picks = {name: np.zeros(len(day), int) for name in
                     ("estimated", "trial_actual", "after_actual", "day_actual")}
            for i in np.flatnonzero(code):
                pred = np.stack([value.estimate(s, c, query[i], True) for s, c in zip(x, y)])
                part = np.stack([value.estimate(s, c[..., None, :], query[i], True)[:, 0]
                                 for s, c in zip(x, phases)])
                delta = part - part[:, :1]
                gap = actual[:, :, i] - delta
                np.testing.assert_allclose(delta[..., 1:].sum(-1),
                                           pred[:, :, 0, 0] - pred[:, :1, 0, 0], atol=1e-8, rtol=0)
                for column, name in ((1, "trial"), (2, "after")):
                    for j, action in enumerate(value.NAMES[1:], 1):
                        errors.append(dict(seed=seed, world=world, day=day[i], member=member[i],
                                           action=action, phase=name, error_m3=gap[k, j, column]))
                for mode, correction in (("estimated", 0.), ("trial_actual", gap[..., 1, None]),
                                         ("after_actual", gap[..., 2, None]),
                                         ("day_actual", gap[..., 1:].sum(-1)[..., None])):
                    table = pred.copy()
                    table[..., 0] += correction
                    if mode == "day_actual":
                        # Both segment substitutions reproduce actual daytime differences.
                        # Use e386 arithmetic for equivalent actions to retain its exact tie ordering.
                        day_volume = daily_totals[:, :, i]
                        np.testing.assert_allclose(table[:, :, 0, 0] - table[:, :1, 0, 0],
                                                   day_volume - day_volume[:, :1], atol=1e-8, rtol=0)
                        table[:, :, 0, 0] = day_volume
                        table[:, :, 1, 0] = day_volume + (pred[:, :, 1, 0] - pred[:, :, 0, 0])
                    picks[mode][i] = weighted.choose(table, base, weights)["learned"]
            for mode, choice in picks.items():
                key = dict(seed=seed, world=world, arm=mode)
                records.extend(dict(**key, day=d, member=m, choice=value.NAMES[a])
                               for d, m, a in zip(day, member, choice))
                selected = np.stack([arms[value.NAMES[a]][j] for j, a in enumerate(choice)])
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
    for name, df, keys in (("decisions", pd.DataFrame(records), ["seed", "world", "arm", "day", "member"]),
                           ("metrics", metrics, ["seed", "world", "arm", "end"])):
        def controls(table):
            mask = table.seed.isin(seeds) & table.arm.isin(["estimated", "day_actual"])
            return table[mask].set_index(keys).sort_index()
        reference = controls(pd.read_csv(HERE.parent / "e386" / (name + ".csv")))
        pd.testing.assert_frame_equal(controls(df)[reference.columns], reference, atol=1e-8, rtol=0)
        df.to_csv(out / (name + ".csv"), index=False)
    metrics.groupby(["arm", "seed"]).half.all().to_csv(out / "by_seed.csv")
    pd.DataFrame(errors).to_csv(out / "phase_errors.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(10, 15), default=list(range(10, 15)))
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    if args.out.resolve() == HERE and sorted(args.seeds) != list(range(10, 15)):
        parser.error("Canonical results require every seed")
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.root, args.seeds, args.out)
