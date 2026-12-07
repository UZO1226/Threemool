"""Fit a short sensor rule using paired volume and water effects under group constraints."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e712"))
import selector


def proposals(data):
    allowed = data.t >= 0
    yield [], np.zeros(len(data), bool)
    yield [], allowed.to_numpy()
    atoms = []
    for sensor in selector.FEATURES:
        x = data[sensor].to_numpy()
        cuts = np.unique(data.loc[allowed & (data.end == 120), sensor].quantile([.25, .5, .75]))
        for cut in cuts:
            for side in ("le", "gt"):
                atom = [sensor, side, float(cut)]
                mask = x <= cut if side == "le" else x > cut
                atoms.append((atom, mask))
                yield [atom], mask
    for (left, a), (right, b) in combinations(atoms, 2):
        if left[0] != right[0]:
            yield [left, right], a & b


def apply(rule, data):
    allow = (data.t >= 0).to_numpy()
    if rule["action"] == "keep":
        return np.zeros(len(data), bool)
    for key, side, val in rule["conditions"]:
        x = data[key].to_numpy()
        allow &= x <= val if side == "le" else x > val
    return allow


def fit(train, dates):
    data = train[train.day.isin(dates[:9] + dates[10:19])].reset_index(drop=True)
    blocks = data.groupby(["world", "end", data.day.isin(dates[:9])]).indices.values()
    packs = [(idx, data.loc[idx, selector.OUTCOMES].to_numpy(), data.baseline_air.iloc[idx].sum())
             for idx in blocks]
    best = -np.inf
    tested = valid = 0
    for cond, mask in proposals(data):
        tested += 1
        minima = []
        for idx, y, volume in packs:
            air, nh, do, avg = mask[idx].astype(float) @ y
            if nh > 1e-8 or do > 1e-8 or avg > .05*len(idx)+1e-8:
                break
            minima.append(-100 * air / volume)
        if len(minima) == len(packs):
            valid += 1
            if min(minima) > best + 1e-10:
                best = min(minima)
                rule = dict(action="cut" if mask.any() else "keep", conditions=cond)
                np.testing.assert_array_equal(apply(rule, data), mask)
    return rule | dict(min_training_saving=best, candidates=tested, feasible=valid)


def evaluate(data, rule, period):
    mask = apply(rule, data)
    group = [data[k] for k in ["day","seed","world","end"]]
    elig = data.t >= 0
    take = pd.Series(mask, index=data.index)
    probability = elig * take.groupby(group).transform("sum") / elig.groupby(group).transform("sum").clip(lower=1)
    output = []
    for method, multiplier in [("direct", take), ("random", probability)]:
        effects = data[selector.OUTCOMES].mul(multiplier, axis=0)
        for key in ["seed","world","end","baseline_air"]:
            effects[key] = data[key]
        effects["selected"] = multiplier
        summary = effects.groupby(["seed","world","end"]).agg({**dict.fromkeys(
            selector.OUTCOMES+["baseline_air"], "mean"), "selected":"sum"})
        summary["saving"] = -100*summary.delta_air/summary.baseline_air
        summary["passed"] = ((summary.saving >= .5-1e-9) & (summary.nh <= 1e-9)
                             & (summary["do"] <= 1e-9) & (summary.mean_nh <= .05+1e-9))
        output.append(summary.assign(mode=method,period=period).reset_index())
    return pd.concat(output,ignore_index=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--fit", action="store_true")
    args = cli.parse_args()
    early = selector.read(args.root, "early")
    dates = sorted(early.day.unique())
    if args.fit:
        rule = fit(early, dates)
        (HERE / "rule.json").write_text(json.dumps(rule, indent=2) + "\n")
        print(rule)
        return
    rule = json.loads((HERE / "rule.json").read_text())
    results = pd.concat([evaluate(early[early.day.isin(dates[20:])],rule,"sep"),
                         evaluate(selector.read(args.root,"late"),rule,"oct_nov")],ignore_index=True)
    results.to_csv(HERE / "metrics.csv", index=False)
    results.groupby(["seed","mode"]).passed.all().unstack().to_csv(HERE / "by_seed.csv")
    print(results.query("end==120").groupby(["period","mode","world"])[["saving","nh","do","selected"]].mean().round(3))


if __name__ == "__main__":
    main()
