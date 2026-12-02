"""Score cut attenuation and separate effects during the pulse from later effects."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e330"))
from verify_bound import physical

PROJECT = "e354_half_cuts"
MEASURES = ["air", "nh", "do", "mean_nh4"]
ARMS = ("original", "early", "late", "both")


def additions(path):
    flow, nh, oxygen = path.transpose(2, 0, 1)
    return np.stack((flow * .25, 15 * (nh > 4.), 15 * (oxygen > 2.)), axis=-1)


def score_cell(root, seed, stage, world):
    cell = Path(f"s{seed}") / stage / world
    old = root / "e325_overnight" / cell
    with np.load(old / "interleaved.npz") as f, np.load(old / "neutral.npz") as n:
        day, member, codes = (f[k] for k in ("day", "member", "code"))
        for k in ("day", "member"):
            np.testing.assert_array_equal(n[k], f[k])
        neutral, original = [np.stack([x[k] for k in ("air", "nh4", "max_do")], axis=-1) for x in (n, f)]
    paths = {"original": original}
    for arm in ARMS[1:]:
        with np.load(root / PROJECT / cell / (arm + ".npz")) as f:
            for k, v in (("day", day), ("member", member), ("code", codes)):
                np.testing.assert_array_equal(f[k], v)
            paths[arm] = f["trace"]
    rows, effects, parts, timing = [], [], [], []
    age = np.arange(120) - (6 * ((codes - 1) // 3))[:, None]
    active = codes[:, None] > 0
    masks = {"early": active & (age >= 0) & (age < 6),
             "late": active & (age >= 6) & (age < 12), "after": active & (age >= 12)}
    key = dict(seed=seed, stage=stage, world=world)
    for arm, path in paths.items():
        diff = additions(path) - additions(neutral)
        values = []
        for label, mask in masks.items():
            values.append((mask[..., None] * diff).sum(axis=1))
            parts.append(dict(**key, arm=arm, period=label, **dict(zip(MEASURES[:3], values[-1].mean(axis=0)))))
        np.testing.assert_allclose(sum(values), physical(path, 120)[:, :3] - physical(neutral, 120)[:, :3],
                                   atol=1e-8, rtol=0)
    for horizon, end in (("day", 95), ("total", 120)):
        base = physical(neutral, end)
        metrics = {k: physical(v, end) - base for k, v in paths.items()}
        for arm, delta in metrics.items():
            mean = delta.mean(axis=0)
            savings = -100 * mean[0] / base[:, 0].mean()
            safe = (mean[1:] <= [0, 0, .05]).all()
            rows.append(dict(**key, horizon=horizon, arm=arm, **dict(zip(MEASURES, mean)), saving_pct=savings,
                             safe=safe, positive=safe and savings>0, half=safe and savings>=.5))
        early = metrics["early"] - metrics["original"]
        late = metrics["late"] - metrics["original"]
        interaction = metrics["both"] - metrics["late"] - early
        np.testing.assert_allclose(interaction, metrics["both"] - metrics["early"] - late, atol=1e-8, rtol=0)
        for label, delta in (("early_only", early), ("late_only", late), ("interaction", interaction)):
            effects.append(dict(**key, horizon=horizon, effect=label, **dict(zip(MEASURES, delta.mean(axis=0)))))
        flat = (codes > 0) & ((codes - 1) % 3 == 0)
        for d in np.unique(day[flat]):
            use = day == d
            assert use.sum() == 5 and flat[use].all()
            diff = (metrics["early"] - metrics["late"])[use].mean(axis=0)
            timing.append(dict(**key, horizon=horizon, day=d, **dict(zip(MEASURES,diff))))
    return rows, effects, parts, timing


def run(root):
    tables = ([], [], [], [])
    for seed in range(10, 15):
        for stage in ("fit", "check"):
            for world in ("raw", "refit"):
                for target, rows in zip(tables, score_cell(root, seed, stage, world)):
                    target.extend(rows)
    metrics, effects, parts, timing = map(pd.DataFrame, tables)
    ref = pd.read_csv(HERE.parent / "e344/metrics.csv").query("arm=='both'")
    paired = metrics.query("arm=='original'").merge(ref, on=["seed", "stage", "world", "horizon"], validate="one_to_one")
    assert len(paired) == 40
    for k in MEASURES + ["saving_pct"]:
        np.testing.assert_allclose(paired[k+"_x"], paired[k+"_y"], atol=1e-8, rtol=0)
    seeds = metrics.groupby(["arm", "seed", "stage"])[["positive", "half"]].all().reset_index()
    six = pd.read_csv(HERE.parent / "e330/six_conditions.csv")[["seed", "world"]].merge(
        metrics.query("stage=='fit' and horizon=='total'"), on=["seed", "world"], validate="one_to_many")
    assert len(six) == 24
    for name, frame in (("metrics",metrics), ("contrasts",effects), ("periods",parts),
                        ("flat_dates",timing), ("by_seed",seeds), ("six_conditions",six)):
        frame.to_csv(HERE / (name + ".csv"), index=False)
    print(metrics.groupby(["arm", "horizon"])[["positive", "half"]].sum())
    print(seeds.groupby(["arm", "seed"]).half.all().groupby("arm").sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
