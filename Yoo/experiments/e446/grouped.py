"""Fit leaf actions against earlier and later mature historical rollouts."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e444"))
import project
sys.path.insert(0, str(HERE.parent / "e440"))
import stable

direct = project.direct
PROJECT = "e446_temporal_leaf_actions"


def menu_cost(bank, left, rows):
    scenarios = []
    for sample, side in zip(bank, left):
        costs = direct.contributions(sample, rows)
        low = costs[side[rows]].sum(axis=0)
        high = costs[~side[rows]].sum(axis=0)
        scenarios.append(low[:, None] + high[None, :])
    return np.concatenate(scenarios, axis=2)


def fit(bank, stage_days, day, row):
    model = project.Model(direct.Rule(int(row.feature), row.threshold, int(row.left), int(row.right)),
                          np.array(json.loads(row.center)), np.array(json.loads(row.scale)))
    blocked = np.unique(np.r_[stage_days-1, stage_days, stage_days+1])
    dates = bank[0].days
    eligible = (dates+1 < day) & ~np.isin(dates, blocked)
    mature = np.unique(dates[eligible])
    assert len(mature) == row.n_dates
    if len(mature) < 8:
        return model, ""
    split = mature[len(mature)//2]
    masks = (eligible & (dates < split), eligible & (dates >= split))
    np.testing.assert_array_equal(masks[0] | masks[1], eligible)
    # Routing to a leaf is independent of the two actions taken there.
    router = replace(model, rule=replace(model.rule, left=0, right=1))
    left = [router.predict(sample.x) == 0 for sample in bank]
    original = tuple(np.searchsorted(direct.IDS, [row.left, row.right]))
    pooled = menu_cost(bank, left, eligible)
    np.testing.assert_allclose(direct.best_index(pooled)[0], direct.scores(pooled[original]), atol=2e-10, rtol=0)
    grouped = np.concatenate([menu_cost(bank, left, mask) for mask in masks], axis=2)
    best, (i, j) = direct.best_index(grouped)
    if direct.scores(grouped[original]) == best:
        i, j = original
    if model.rule.feature < 0:
        j = i
    updated = replace(model, rule=replace(model.rule, left=int(direct.IDS[i]), right=int(direct.IDS[j])))
    checked = []
    for mask in masks:
        for sample in bank:
            costs = direct.contributions(sample, mask)
            selected = np.searchsorted(direct.IDS, updated.predict(sample.x[mask]))
            checked.append(costs[np.arange(len(selected)), selected].sum(axis=0))
    np.testing.assert_allclose(direct.scores(np.concatenate(checked)), best, atol=2e-10, rtol=0)
    return updated, str(split)


def evaluate(root, seed, smoke):
    planner = direct.planner
    bank = [direct.extract(planner.expanded.load(root, seed, w)) for w in direct.WORLDS]
    np.testing.assert_array_equal(bank[0].days, bank[1].days)
    base = root / project.PROJECT / f"s{seed}"
    frozen = pd.read_csv(base/"rules.csv", float_precision="round_trip").set_index(["stage", "day"])
    saved = pd.read_csv(base/"metrics.csv").query("method=='projection'").set_index(["stage", "world", "correction", "end"])
    study = planner.prior.pi.HistoricalStudy(seed, root/PROJECT)
    rules, metrics = [], []
    for stage in stable.STAGES:
        cases = {w: planner.prior.load(root, seed, stage, w) for w in stable.WORLDS}
        dates = np.unique(cases["raw"].day.astype("datetime64[D]"))
        models = {}
        for day in dates:
            row = frozen.loc[stage, str(day)]
            model, split = fit(bank, dates, day, row)
            models[day] = {"grouped": model}
            rules.append(dict(seed=seed, stage=stage, day=str(day), n_dates=row.n_dates, split=split,
                              was_left=row.left, was_right=row.right, left=model.rule.left, right=model.rule.right))
        for world, case in cases.items():
            masks, trace = direct.live(study, case, stage, world, models, "grouped")
            cell = stable.load(root, seed, stage, world)
            with np.load(base/f"{stage}_{world}_projection.npz") as anchor:
                np.testing.assert_array_equal(anchor["day"], cell.day)
                np.testing.assert_array_equal(anchor["member"], cell.member)
                original, old_trace = anchor["mask"], anchor["trace"]
            changed = np.count_nonzero((trace != old_trace).any(axis=(1, 2)))
            for method, ids in (("pooled", original), ("grouped", masks)):
                delta = cell.delta[np.arange(len(ids)), np.searchsorted(stable.MASKS, ids)].mean(axis=0)
                for j, key in enumerate(stable.CONDITIONS):
                    d = delta[j]
                    saving = -100*d[0]/cell.air_base[j]
                    safe = (d[1:] <= stable.LIMIT[1:] + 1e-9).all()
                    if method == "pooled":
                        prev = saved.loc[stage, world, "carry" if key == "day" else key, 95 if key == "day" else 120]
                        np.testing.assert_allclose([*d, saving], prev[[*direct.MEASURES, "saving_pct"]].to_numpy(float), atol=1e-8, rtol=0)
                    metrics.append(dict(seed=seed, stage=stage, world=world, method=method, endpoint=key,
                                        changed_paths=changed, saving_pct=saving, safe=safe, half=safe and saving>=.5-1e-9,
                                        **dict(zip(direct.MEASURES, d))))
            if smoke:
                print(seed, stage, world, "verified pooled score, group minima and actual 120-step choices", flush=True)
                return
            planner.prior.pi.publish(study.out/f"{stage}_{world}.npz", day=case.day, member=case.member, mask=masks, trace=trace)
        print(seed, stage, "complete", flush=True)
    for name, table in (("rules", rules), ("metrics", metrics)):
        pd.DataFrame(table).to_csv(study.out/f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.seed is not None:
        evaluate(args.root, args.seed, args.smoke)
    else:
        for name in ("metrics", "rules"):
            table = pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10, 15)])
            table.to_csv(HERE/f"{name}.csv", index=False)
            if name == "metrics":
                table.query("endpoint in ['day','carry']").groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
