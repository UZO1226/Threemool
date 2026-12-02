"""Fit a two-sequence flow controller from individual and paired standardized sensors."""
import argparse
from dataclasses import dataclass, replace
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e439"))
import direct

PROJECT = "e444_two_sensor_flow"
PAIRS = [(i, j, sign) for i, j in combinations(range(6), 2) for sign in (1, -1)]
METHODS = ("axis", "projection")


def expand(x, center, scale):
    values = np.full((len(x), 6+len(PAIRS)), np.inf)
    values[:, :6] = x
    active = np.isfinite(x).all(axis=1)
    z = (x[active] - center)/scale
    values[active, 6:] = np.column_stack([z[:, i]+sign*z[:, j] for i, j, sign in PAIRS])
    return values


@dataclass
class Model:
    rule: direct.Rule
    center: np.ndarray
    scale: np.ndarray

    def predict(self, x):
        if self.rule.feature < 6:
            return self.rule.predict(x)
        return self.rule.predict(expand(x, self.center, self.scale))


def fitted(bank, valid, axis):
    if not valid.any():
        assert axis == direct.Rule()
        return Model(axis, np.zeros(6), np.ones(6))
    x = np.concatenate([s.x[s.active & valid] for s in bank])
    if not len(x):
        return Model(axis, np.zeros(6), np.ones(6))
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1
    expanded = [replace(s, x=expand(s.x, center, scale)) for s in bank]
    selected = direct.learn(expanded, valid)["sensor"]
    axis_cost, learned_cost = [], []
    for sample in expanded:
        costs = direct.contributions(sample, valid)
        for rule, out in ((axis, axis_cost), (selected, learned_cost)):
            plans = rule.predict(sample.x[valid])
            out.append(costs[np.arange(len(plans)), np.searchsorted(direct.IDS, plans)].sum(axis=0))
    before = direct.scores(np.concatenate(axis_cost))
    after = direct.scores(np.concatenate(learned_cost))
    assert after <= before or np.allclose(after, before, rtol=0, atol=2e-10)
    if selected.feature < 6:
        assert selected == axis
    return Model(selected, center, scale)


def train(root, seed, stage, bank, evaluation_days):
    days = np.unique(evaluation_days)
    excluded = np.unique(np.r_[days-1, days, days+1])
    base = pd.read_csv(root/direct.PROJECT/f"s{seed}"/"rules.csv", float_precision="round_trip")
    base = base.query("stage==@stage and method=='sensor'").set_index("day")
    cache, models, records = {}, {}, []
    for day in days:
        row = base.loc[str(day)]
        f = -1 if row.feature == "constant" else direct.FEATURES.index(row.feature)
        axis = direct.Rule(f, row.threshold, int(row.left), int(row.right))
        valid = (bank[0].days+1 < day) & ~np.isin(bank[0].days, excluded)
        seen = np.unique(bank[0].days[valid])
        assert row.n_dates == len(seen)
        key = valid.tobytes(), axis
        if key not in cache:
            cache[key] = fitted(bank, valid, axis)
        model = cache[key]
        models[day] = {"axis": axis, "projection": model}
        r = model.rule
        i, j, sign = PAIRS[r.feature-6] if r.feature >= 6 else (r.feature, -1, 0)
        records.append(dict(seed=seed, stage=stage, day=str(day), n_dates=len(seen), feature=r.feature,
                            first=direct.FEATURES[i] if i >= 0 else "constant",
                            second=direct.FEATURES[j] if j >= 0 else "", sign=sign,
                            threshold=r.threshold, left=r.left, right=r.right,
                            center=json.dumps(model.center.tolist()), scale=json.dumps(model.scale.tolist())))
    return models, records


def run(root, seed, smoke):
    planner = direct.planner
    bank = [direct.extract(planner.expanded.load(root, seed, w)) for w in direct.WORLDS]
    study = planner.prior.pi.HistoricalStudy(seed, root/PROJECT)
    rules, metrics, choices = [], [], []
    for stage in ("fit", "check"):
        cases = {w:planner.prior.load(root, seed, stage, w) for w in direct.WORLDS}
        models, rows = train(root, seed, stage, bank, cases["raw"].day.astype("datetime64[D]"))
        rules.extend(rows)
        for world, case in cases.items():
            with np.load(root/direct.PROJECT/f"s{seed}"/f"{stage}_{world}_sensor.npz") as anchor, np.load(
                    root/"e438_robust_flow_allocation"/f"s{seed}"/f"{stage}_{world}.npz") as tails:
                np.testing.assert_array_equal(tails["day"], case.day)
                np.testing.assert_array_equal(tails["member"], case.member)
                for method in METHODS:
                    masks, trace = direct.live(study, case, stage, world, models, method)
                    if method == "axis":
                        np.testing.assert_array_equal(masks, anchor["mask"])
                        np.testing.assert_array_equal(trace, anchor["trace"])
                    index = np.searchsorted(direct.IDS, masks)
                    for correction in ("carry", "nh4", "water"):
                        a, b = trace, case.neutral
                        if correction != "carry":
                            a = np.concatenate((trace[:, :96], tails[correction][index, np.arange(len(index))]), axis=1)
                            b = np.concatenate((b[:, :96], tails[f"neutral_{correction}"]), axis=1)
                        v, neutral = [planner.contrast.physical(z).mean(axis=0) for z in (a,b)]
                        for j, end in enumerate((95,120)):
                            metrics.append(dict(seed=seed, stage=stage, world=world, method=method,
                                                correction=correction, end=end, **planner.balance.veto.stats(v[j],neutral[j])))
                    for i, mask in enumerate(masks):
                        choices.append(dict(seed=seed, stage=stage, world=world, method=method,
                                            day=case.day[i], member=case.member[i], mask=mask))
                    if not smoke:
                        planner.prior.pi.publish(study.out/f"{stage}_{world}_{method}.npz", day=case.day,
                                                 member=case.member, mask=masks, trace=trace)
            if smoke:
                print(seed, "checked axis reproduction, train dominance and live projected decisions", flush=True)
                return
        print(seed, stage, "verified", flush=True)
    for name, data in (("rules",rules),("metrics",metrics),("choices",choices)):
        pd.DataFrame(data).to_csv(study.out/f"{name}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.seed is None:
        for name in ("rules", "metrics", "choices"):
            rows = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            rows.to_csv(HERE/f"{name}.csv", index=False)
            if name == "metrics":
                rows.groupby(["seed","method","correction","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
    else:
        run(a.root, a.seed, a.smoke)
