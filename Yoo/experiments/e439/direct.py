"""Learn a flow sequence rule from the measured costs of completed paired training days."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e433"))
import planner

PROJECT = "e439_direct_flow_rule"
IDS = planner.IDS
WORLDS = planner.prior.pi.WORLDS
MEASURES = ("air", "nh", "do", "mean_nh4")
FEATURES = ("nh_change", "do_change", "air_30m", "nh_now", "do_now", "flow_gap")


@dataclass
class Sample:
    days: np.ndarray
    active: np.ndarray
    x: np.ndarray
    outcomes: np.ndarray
    neutral: np.ndarray


@dataclass(frozen=True)
class Rule:
    feature: int = -1
    threshold: float = 0
    left: int = 0
    right: int = 0

    def predict(self, x):
        if self.feature < 0:
            return np.full(len(x), self.left)
        return np.where(x[:, self.feature] <= self.threshold, self.left, self.right)


def extract(case):
    active = case.code > 0
    x = np.full((len(active), len(FEATURES)), np.inf)
    rows = np.flatnonzero(active)
    x[rows] = planner.observed(case, rows, 0, 0)
    assert np.isfinite(x[active]).all()
    outcomes = planner.contrast.physical(case.paths[IDS]).swapaxes(0, 1)
    neutral = planner.contrast.physical(case.neutral)
    np.testing.assert_array_equal(outcomes[~active], np.broadcast_to(neutral[~active, None], outcomes[~active].shape))
    return Sample(case.day.astype("datetime64[D]"), active, x, outcomes, neutral)


def contributions(sample, rows):
    base = sample.neutral[rows]
    costs = sample.outcomes[rows] - base[:, None]
    costs[..., 0] *= 100 / (.5 * base[:, :, 0].mean(axis=0))
    costs[..., 0] += 1
    costs[..., 1:3] /= 15
    costs[..., 3] = costs[..., 3] / .05 - 1
    return costs / len(base)


def scores(cost):
    # Final dimensions contain scenarios (both worlds and both times) and four limits.
    violation = np.round(np.maximum(cost.max(axis=(-1, -2)), 0), 10)
    air = np.round(cost[..., 0].max(axis=-1), 10)
    return violation, air


def best_index(cost):
    violation, air = scores(cost)
    smallest = violation.min()
    tie = violation == smallest
    best_air = air[tie].min()
    index = np.unravel_index(np.flatnonzero(tie & (air == best_air))[0], air.shape)
    return (smallest, best_air), index


def learn(samples, rows):
    if not rows.any():
        return {"fixed": Rule(), "sensor": Rule()}
    costs = [contributions(s, rows) for s in samples]
    total = [c.sum(axis=0) for c in costs]
    key, (a,) = best_index(np.concatenate(total, axis=1))
    fixed = Rule(left=int(IDS[a]), right=int(IDS[a]))
    selected = fixed
    x = [s.x[rows] for s in samples]
    for f in range(x[0].shape[1]):
        values = np.unique(np.concatenate([v[:, f] for v in x]))
        thresholds = values[np.isfinite(values)][:-1]
        if not len(thresholds):
            continue
        sorted_values, sums = [], []
        for v, c in zip(x, costs):
            order = np.argsort(v[:, f], kind="stable")
            sorted_values.append(v[order, f])
            sums.append(np.concatenate((np.zeros_like(c[:1]), np.cumsum(c[order], axis=0))))
        for start in range(0, len(thresholds), 32):
            block = thresholds[start:start+32]
            cells = []
            for values, cumulative, full in zip(sorted_values, sums, total):
                left = cumulative[np.searchsorted(values, block, side="right")]
                cells.append(left[:, :, None] + (full - left)[:, None, :])
            score, (i, lo, hi) = best_index(np.concatenate(cells, axis=-2))
            if score < key:
                selected = Rule(f, float(block[i]), int(IDS[lo]), int(IDS[hi]))
                key = score
    for rule, expected in ((fixed, best_index(np.concatenate(total, axis=1))[0]), (selected, key)):
        direct = []
        for v, c in zip(x, costs):
            indices = np.searchsorted(IDS, rule.predict(v))
            direct.append(c[np.arange(len(v)), indices].sum(axis=0))
        np.testing.assert_allclose(scores(np.concatenate(direct, axis=0)), expected, rtol=0, atol=2e-10)
    return {"fixed": fixed, "sensor": selected}


def fit_dates(bank, days):
    dates = np.unique(days)
    excluded = np.unique(np.r_[dates-1, dates, dates+1])
    histories = bank[0].days
    np.testing.assert_array_equal(histories, bank[1].days)
    models, records = {}, []
    for day in dates:
        valid = (histories+1 < day) & ~np.isin(histories, excluded)
        kept = np.unique(histories[valid])
        models[day] = learn(bank, valid)
        for name, rule in models[day].items():
            records.append(dict(day=str(day), method=name, n_dates=len(kept), last=str(kept[-1]) if len(kept) else "",
                                feature=FEATURES[rule.feature] if rule.feature >= 0 else "constant",
                                threshold=rule.threshold, left=rule.left, right=rule.right))
    return models, records


def live(study, case, stage, world, models, name, decision_inputs=None):
    sample = extract(case)
    chosen = np.zeros(len(case.day), dtype=int)
    begin = np.where(sample.active, 12+6*((case.code-1)//3), 120)
    visited = np.zeros(len(chosen), dtype=int)
    def select(t, obs, log, base, goal, candidate, accepted):
        active = (t == begin) & (candidate < base)
        start = np.flatnonzero(t == begin+2)
        if len(start):
            permitted = np.where(accepted, candidate, base)
            x = planner.features(np.stack([step[start] for step in log[-3:]], axis=1),
                                 np.minimum(base, permitted)[start], np.maximum(base, permitted)[start])
            np.testing.assert_array_equal(x, sample.x[start])
            if decision_inputs is not None:
                x = decision_inputs(t, obs[start], x)
            for i, row in enumerate(start):
                chosen[row] = models[sample.days[row]][name].predict(x[i:i+1])[0]
                visited[row] += 1
        rows = np.flatnonzero((begin+2 <= t) & (t < begin+6))
        if len(rows):
            high = (chosen[rows] & (1 << (t-begin[rows]-2))) != 0
            active[rows] = np.where(high, candidate[rows] > base[rows], candidate[rows] < base[rows])
        return active
    trace, _ = planner.prior.pi.simulate(study, world, study.dates[stage], case.code, "both",
                                         initial_pulse=False, recovery_switch=select)
    np.testing.assert_array_equal(visited, sample.active.astype(int))
    np.testing.assert_array_equal(trace, case.paths[chosen, np.arange(len(chosen))])
    return chosen, trace


def evaluate(root, seed, smoke):
    bank = [extract(planner.expanded.load(root, seed, w)) for w in WORLDS]
    study = planner.prior.pi.HistoricalStudy(seed, root / PROJECT)
    records, metrics, actions = [], [], []
    for stage in ("fit", "check"):
        cases = {w: planner.prior.load(root, seed, stage, w) for w in WORLDS}
        models, details = fit_dates(bank, cases["raw"].day.astype("datetime64[D]"))
        records.extend(dict(seed=seed, stage=stage, **d) for d in details)
        for w, case in cases.items():
            with np.load(root / "e438_robust_flow_allocation" / f"s{seed}" / f"{stage}_{w}.npz") as tails:
                np.testing.assert_array_equal(tails["day"], case.day)
                np.testing.assert_array_equal(tails["member"], case.member)
                np.testing.assert_array_equal(tails["masks"], IDS)
                for name in ("sensor", "fixed"):
                    chosen, trace = live(study, case, stage, w, models, name)
                    idx = np.searchsorted(IDS, chosen)
                    for correction in ("carry", "nh4", "water"):
                        if correction == "carry":
                            actual, ref = trace, case.neutral
                        else:
                            actual = np.concatenate((trace[:, :96], tails[correction][idx, np.arange(len(idx))]), axis=1)
                            ref = np.concatenate((case.neutral[:, :96], tails[f"neutral_{correction}"]), axis=1)
                        a, b = (planner.contrast.physical(t).mean(axis=0) for t in (actual, ref))
                        for j, end in enumerate((95, 120)):
                            metrics.append(dict(seed=seed, stage=stage, world=w, method=name, correction=correction,
                                                end=end, **planner.balance.veto.stats(a[j], b[j])))
                    for i, mask in enumerate(chosen):
                        actions.append(dict(seed=seed, stage=stage, world=w, method=name, day=case.day[i],
                                            member=case.member[i], mask=mask))
                    if not smoke:
                        planner.prior.pi.publish(study.out / f"{stage}_{w}_{name}.npz", day=case.day,
                                                 member=case.member, mask=chosen, trace=trace)
            if smoke:
                assert any(r["n_dates"] == 0 for r in details) and any(r["n_dates"] > 0 for r in details)
                print(seed, "verified temporal split, direct sums and both live policies", flush=True)
                return
        print(seed, stage, "verified", flush=True)
    for name, data in (("rules", records), ("metrics", metrics), ("choices", actions)):
        pd.DataFrame(data).to_csv(study.out / f"{name}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.seed is not None:
        evaluate(args.root, args.seed, args.smoke)
    else:
        for file in ("rules", "metrics", "choices"):
            table = pd.concat([pd.read_csv(args.root / PROJECT / f"s{s}" / f"{file}.csv") for s in range(10, 15)])
            table.to_csv(HERE / f"{file}.csv", index=False)
            if file == "metrics":
                table.groupby(["seed", "stage", "method", "correction"]).half.all().to_csv(HERE / "by_seed.csv")
