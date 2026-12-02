"""Replace daytime and overnight air volumes individually in the frozen e383 decision."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e383"))
from components import weighted, value

MODES = ("estimated", "day_actual", "night_actual", "true_air")


def decide(prediction, measured, night, base, weights):
    # World x action x endpoint x measure. Water is always predicted.
    air = prediction[..., 0]
    actual = measured[..., 0]
    predicted_night = air[..., 1] - air[..., 0]
    choices = {}
    for mode in MODES:
        table = prediction.copy()
        if mode == "day_actual":
            table[..., 0, 0] = actual[..., 0]
            table[..., 1, 0] = actual[..., 0] + predicted_night
        elif mode == "night_actual":
            table[..., 1, 0] = air[..., 0] + night
        elif mode == "true_air":
            table[..., 0] = actual
        choices[mode] = weighted.choose(table, base, weights)["learned"]
    return choices


def run(root):
    records, metrics = [], []
    for seed in range(10, 15):
        with np.load(root / "e324_interleaved_starts" / f"s{seed}" / "rules_check.npz") as rules:
            dates = rules["training_days"][:-1]
        x, y, scale, use = value.training(root, seed, dates)
        gain, admissible, base = weighted.training_scores(root, seed, dates)
        weights, _, _ = weighted.prices(gain, admissible)
        paths, queries = [], []
        for index, world in enumerate(value.WORLDS):
            day, member, code, arms = value.directions.load(root, seed, "check", world)
            if index:
                for reference, item in zip(keys, (day, member, code)):
                    np.testing.assert_array_equal(reference, item)
            keys = (day, member, code)
            starts = np.where(code > 0, 6 * ((code - 1) // 3) + 12, 120)
            queries.append(value.features(arms["off"], starts)[:, use] / scale[use])
            paths.append(np.stack([arms[name] for name in value.NAMES]))
        # World x action x route x endpoint x measure
        costs = np.asarray([[[value.physical(path, end) for end in (95, 120)]
                             for path in world] for world in paths]).swapaxes(2, 3)
        night = np.asarray(paths)[:, :, :, 95:, 0].sum(axis=-1) * .25
        np.testing.assert_allclose(night, costs[..., 1, 0] - costs[..., 0, 0], atol=1e-8, rtol=0)
        for k, world in enumerate(value.WORLDS):
            picks = {mode: np.zeros(len(day), dtype=int) for mode in MODES}
            for i in np.flatnonzero(code):
                pred = np.stack([value.estimate(s, c, queries[k][i], True) for s, c in zip(x, y)])
                for mode, action in decide(pred, costs[:, :, i], night[:, :, i], base, weights).items():
                    picks[mode][i] = action
            for mode, chosen in picks.items():
                key = dict(seed=seed, world=world, arm=mode)
                for d, m, a in zip(day, member, chosen):
                    records.append(dict(**key, day=d, member=m, choice=value.NAMES[a]))
                selected = paths[k][chosen, np.arange(len(day))]
                for j, end in enumerate((95, 120)):
                    ref = costs[k, 0, :, j]
                    diff = value.physical(selected, end) - ref
                    mean = diff.mean(axis=0)
                    pct = -100 * mean[0] / ref[:, 0].mean()
                    safe = (mean[1:] <= [0., 0., .05]).all()
                    metrics.append(dict(**key, end=end, saving_pct=pct, safe=safe, half=safe and pct >= .5,
                                        hurt_water=(diff[:, 1:] > [0., 0., .05]).any(axis=1).sum(),
                                        **dict(zip(value.directions.old.scores.MEASURES, mean))))
    decisions, results = pd.DataFrame(records), pd.DataFrame(metrics)
    for name, frame, keys in (("decisions", decisions, ["seed", "world", "arm", "day", "member"]),
                              ("metrics", results, ["seed", "world", "arm", "end"])):
        reference = pd.read_csv(HERE.parent / "e383" / (name + ".csv"))
        def controls(data):
            return data[data.arm.isin(["estimated", "true_air"])].set_index(keys).sort_index()
        control = controls(reference)
        pd.testing.assert_frame_equal(controls(frame)[control.columns], control, atol=1e-8, rtol=0)
        frame.to_csv(HERE / (name + ".csv"), index=False)
    results.groupby(["arm", "seed"]).half.all().to_csv(HERE / "by_seed.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
