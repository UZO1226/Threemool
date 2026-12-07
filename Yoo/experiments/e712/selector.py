"""Use paired simulated effects to choose once between two complete control paths."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e711"))
from capture import FEATURES, OUTCOMES, PROJECT

KEYS = ["seed", "world", "day", "member"]
WORLDS = ("raw", "refit")


def fit(train):
    rules = {}
    for world in WORLDS:
        rows = train[(train.world == world) & (train.t >= 0)]
        assert rows.day.nunique() == 19
        y = rows[OUTCOMES].to_numpy()
        scale = y.std(axis=0)
        scale[scale == 0] = 1
        weights = 1 / rows.groupby("day").day.transform("size")
        forest = RandomForestRegressor(n_estimators=128, max_depth=4, min_samples_leaf=25,
                                       random_state=711, n_jobs=1)
        forest.fit(rows[FEATURES].to_numpy(), y / scale, sample_weight=weights)
        rules[world] = forest, scale
    return rules


def decide(rules, x):
    worst = np.maximum.reduce([forest.predict(x) * scale for forest, scale in rules.values()])
    accept = ((worst[:, 0] < 0) & (worst[:, 1] <= 0) & (worst[:, 2] <= 0)
              & (worst[:, 3] <= .05))
    return accept, worst


def evaluate(data, rules, folder):
    starts = data[data.end == 120][KEYS + ["t"] + FEATURES].copy().reset_index(drop=True)
    assert not starts.duplicated(KEYS).any()
    used = starts.t >= 0
    accept, worst = decide(rules, starts.loc[used, FEATURES].to_numpy())
    starts["selected"] = False
    starts.loc[used, "selected"] = accept
    for i, name in enumerate(OUTCOMES):
        starts.loc[used, "pred_" + name] = worst[:, i]
    decisions = starts[KEYS + ["selected"]]
    f = data.merge(decisions, on=KEYS, validate="many_to_one")
    f["eligible"] = f.t >= 0
    group = f.groupby(["seed","world","day","end"])
    rate = group.selected.transform("sum") / group.eligible.transform("sum").clip(lower=1)
    random = f.eligible * rate
    np.testing.assert_allclose(random.groupby([f.seed,f.world,f.day,f.end]).sum(), group.selected.sum())
    safe = (f.delta_air < 0) & (f.nh <= 0) & (f["do"] <= 0) & (f.mean_nh <= .05)
    both_safe = safe.groupby([f[k] for k in KEYS]).transform("all")
    hindsight = []
    for name, mask in [("energy_bound", f.delta_air < 0), ("joint_hindsight", both_safe)]:
        costs = f[OUTCOMES].multiply(mask, axis=0)
        costs = costs.assign(seed=f.seed, world=f.world, end=f.end, baseline_air=f.baseline_air)
        mean = costs.groupby(["seed","world","end"]).mean()
        mean["saving"] = -100 * mean.delta_air / mean.baseline_air
        hindsight.append(mean.assign(diagnostic=name).reset_index())
    pd.concat(hindsight).to_csv(folder / "hindsight.csv", index=False)
    rows = []
    for mode, prop in [("base", 0.), ("always", f.eligible), ("random", random), ("sensor", f.selected)]:
        outcomes = f[OUTCOMES].multiply(prop, axis=0)
        for name in ("baseline_air","eligible","seed","world","end","day"):
            outcomes[name] = f[name]
        outcomes["taken"] = prop
        measures = outcomes.groupby(["seed","world","end"])[OUTCOMES + ["baseline_air"]].mean()
        measures["saving"] = -100 * measures.delta_air / measures.baseline_air
        measures["passed"] = ((measures.saving >= .5-1e-9) & (measures.nh <= 1e-9)
                              & (measures["do"] <= 1e-9) & (measures.mean_nh <= .05+1e-9))
        counts = outcomes.groupby(["seed","world","end"])[["taken","eligible"]].sum()
        rows.append(measures.join(counts).assign(mode=mode).reset_index())
    scores = pd.concat(rows, ignore_index=True)
    scores.to_csv(folder / "metrics.csv", index=False)
    starts[KEYS + ["t","selected"] + ["pred_"+k for k in OUTCOMES]].to_csv(
        folder / "decisions.csv", index=False)
    flags = scores.groupby(["seed","mode"]).passed.all().unstack()
    flags.to_csv(folder / "by_seed.csv")
    print(folder.name)
    print(scores.query("end==120").groupby(["mode","world"])[["saving","nh","do","taken"]].mean().round(3))
    return flags


def read(root, part):
    paths = [root / PROJECT / f"s{s}/{part}.csv" for s in range(10, 15)]
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    early, late = read(args.root, "early"), read(args.root, "late")
    dates = sorted(early.day.unique())
    assert (len(dates), late.day.nunique()) == (40, 39)
    train = early[(early.day.isin(dates[:19])) & (early.end == 120)]
    hold = early[early.day.isin(dates[20:])]
    assert pd.Timestamp(train.day.max()) + pd.Timedelta(days=1, hours=6, minutes=12) < pd.Timestamp(hold.day.min())
    assert hold.day.max() < late.day.min()
    rules = fit(train)
    path = args.root / PROJECT / "selector.joblib"
    joblib.dump(rules, path)
    rules = joblib.load(path)
    first = evaluate(hold, rules, HERE)
    second = evaluate(late, rules, HERE.parent / "e713")
    both = first & second
    both.to_csv(HERE.parent / "e713/both_periods.csv")
    print("same seeds across both periods", both.sum().to_dict())


if __name__ == "__main__":
    main()
