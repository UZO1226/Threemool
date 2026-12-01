"""Evaluate one frozen extra cut rule on the holds of the e251 gate."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e251"))
from gate import KEY, MODELS, OUTCOMES, load_cell

FEATURES = ("nh4", "max_do", "inflow", "previous_air", "proposal")
IDS = ["prefix", "seed", "model"]


def load(source, archive):
    reference = pd.read_csv(archive / "decisions.csv").query("policy == 'z'")
    frames = []
    for prefix in (108, 148):
        for seed in range(10, 15):
            frame, blocks = load_cell(source, archive, prefix, seed)
            saved = joblib.load(archive / f"gate_{prefix}_{seed}.joblib")
            columns = []
            for name in ("obs", "z"):
                x = blocks[name]
                columns.append(saved["scalers"][name].transform(x) / np.sqrt(x.shape[1]))
            model, threshold = saved["models"]["z"]
            score = model.predict(np.column_stack(columns))
            frame["chosen"] = score > threshold
            frame["train"] = frame.day.isin(saved["train_dates"])
            assert sorted(set(frame.loc[frame.train, "day"])) == sorted(set(frame.day))[:20]
            obs = blocks["obs"]
            for name, value in zip(FEATURES, (obs[:, 0], obs[:, 2:5].max(1), obs[:, 5], obs[:, 10], obs[:, 11])):
                frame[name] = value
            frame["prefix"], frame["seed"] = prefix, seed
            logged = reference.query("prefix == @prefix and seed == @seed").set_index(["model", *KEY])
            actual = frame.loc[~frame.train].set_index(["model", *KEY])
            logged = logged.loc[actual.index]
            for field in ("chosen", "label"):
                np.testing.assert_array_equal(logged[field], actual[field])
            for field in OUTCOMES:
                np.testing.assert_allclose(logged["delta_" + field], actual["delta_" + field], atol=1e-9, rtol=0)
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def select(frame, name, threshold, side):
    mask = frame[name] <= threshold if side == "le" else frame[name] > threshold
    return ~frame.chosen & mask


def effects(frame, weight):
    return {k: (frame["delta_" + k] * weight).mean() for k in OUTCOMES}


def passes(values):
    return values["air"] <= -1 and values["nh_minutes"] <= 0 and values["do_minutes"] <= 0


def discover(train):
    held = train.loc[~train.chosen]
    records = []
    for feature in FEATURES:
        for quantile in (.25, .50, .75):
            threshold = held[feature].quantile(quantile)
            for side in ("le", "gt"):
                rows = []
                for model in MODELS:
                    cell = train.loc[train.model == model]
                    added = select(cell, feature, threshold, side)
                    rate = added.sum() / (~cell.chosen).sum()
                    delta = effects(cell, added)
                    rows.append(dict(support=.10 <= rate <= .60 and cell.loc[added, "day"].nunique() >= 5,
                                     gain=cell.loc[added, "label"].mean() - cell.loc[~cell.chosen, "label"].mean(),
                                     saving=-delta["air"], operational=passes(delta)))
                records.append(dict(feature=feature, quantile=quantile, threshold=threshold, side=side,
                                    support=all(r["support"] for r in rows),
                                    operational=all(r["operational"] for r in rows),
                                    gain=min(r["gain"] for r in rows), saving=min(r["saving"] for r in rows)))
    candidates = pd.DataFrame(records)
    supported = candidates.loc[candidates.support]
    feasible = supported.loc[supported.operational & (supported.gain > 0)]
    pool = feasible if len(feasible) else supported
    ranked = pool.sort_values(["gain", "saving"], ascending=False, kind="stable")
    return candidates, ranked.iloc[0] if len(ranked) else None, bool(len(feasible))


def evaluate(cell):
    held = ~cell.chosen
    add = cell.added
    found = add & cell.label
    opportunities = held & cell.label
    rate = add.sum() / held.sum() if held.any() else 0
    baseline = cell.loc[held, "label"].mean()
    precision = cell.loc[add, "label"].mean()
    gain = precision - baseline
    added = effects(cell, add)
    combined = effects(cell, add | cell.chosen)
    values = dict(n=len(cell), held=held.sum(), missed=opportunities.sum(), added=add.sum(),
                  hits=found.sum(), hit_days=cell.loc[found, "day"].nunique(),
                  precision=precision, prevalence=baseline, gain=gain,
                  recall=found.sum()/opportunities.sum() if opportunities.any() else np.nan,
                  random_hits=opportunities.sum()*rate)
    for name, delta in (("base", effects(cell, cell.chosen)), ("added", added), ("combined", combined),
                        ("random_added", effects(cell, held * rate)), ("oracle_added", effects(cell, opportunities))):
        values.update({name+"_"+k: v for k, v in delta.items()})
    values["signal"] = values["hit_days"] >= 3 and gain >= .05
    values["practical"] = passes(added) and passes(combined)
    return values


def run(source, archive, out):
    out.mkdir(parents=True, exist_ok=True)
    data = load(source, archive)
    candidates, rule, admissible = discover(data.loc[data.train & data.prefix.eq(108)])
    candidates.to_csv(out / "candidates.csv", index_label="candidate")
    test = data.loc[~data.train].copy()
    test["added"] = False if rule is None else select(test, rule.feature, rule.threshold, rule.side)
    assert not (test.added & test.chosen).any()
    test.to_csv(out / "evaluation.csv", index=False)
    metrics = pd.DataFrame([dict(zip(IDS, key), **evaluate(cell)) for key, cell in test.groupby(IDS)])
    metrics.to_csv(out / "metrics.csv", index=False)
    pair_keys = ["prefix", "seed", *KEY]
    pairs = test.groupby(pair_keys).agg(models=("model", "nunique"), any_old=("chosen", "any"),
                                         both_added=("added", "all"), positive=("label", "all")).reset_index()
    assert pairs.models.eq(2).all() and test.groupby(pair_keys).label.nunique().eq(1).all()
    pairs["both_missed"] = ~pairs.any_old & pairs.positive
    pairs["both_recovered"] = pairs.both_added & pairs.positive
    pairs.groupby("prefix")[["positive", "both_missed", "both_recovered"]].sum().to_csv(out/"paired.csv")
    verdict = metrics.groupby("seed")[["signal", "practical"]].all()
    verdict["advance"] = admissible & verdict.signal & verdict.practical
    verdict.to_csv(out/"verdict.csv")
    print("train admissible:", admissible, "selected:", rule)
    print(verdict.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "archive", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.source, args.archive, args.out)
