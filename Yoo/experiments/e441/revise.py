"""Reconsider the final three flow choices once after executing the first prescribed choice."""
import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e439"))
import direct

planner = direct.planner
IDS = direct.IDS
PROJECT = "e441_revise_after_first_flow"
OPTIONS = np.array(list(product(IDS[IDS % 2 == 0], IDS[IDS % 2 == 1])))
METHODS = ("anchor", "early", "updated")


@dataclass(frozen=True)
class Edit:
    side: str = "never"
    feature: int = 0
    cut: float = 0.
    option: int = 0

    def apply(self, initial, x):
        use = np.zeros(len(x), dtype=bool)
        if self.side == "always":
            use[:] = True
        elif self.side == "left":
            use = x[:, self.feature] <= self.cut
        elif self.side == "right":
            use = x[:, self.feature] > self.cut
        return np.where(use, OPTIONS[self.option, initial % 2], initial)


def responses(case):
    active = np.flatnonzero(case.code)
    value = np.full((len(case.day), 2, 6), np.inf)
    for prefix in range(2):
        value[active, prefix] = planner.observed(case, active, 1, prefix)
    assert np.isfinite(value[active]).all()
    return direct.extract(case), value


def historical_edits(bank, valid, root_rule):
    if not valid.any():
        return {"early": Edit(), "updated": Edit()}
    data = []
    for sample, observed in bank:
        x = sample.x[valid]
        initial = np.where(sample.active[valid], root_rule.predict(x), 0)
        rows = np.arange(len(x))
        cost = direct.contributions(sample, valid)
        index = np.searchsorted(IDS, initial)
        original = cost[rows, index]
        plans = OPTIONS[:, initial % 2].T
        alternative = cost[rows[:, None], np.searchsorted(IDS, plans)]
        changes = alternative - original[:, None]
        later = observed[valid][rows, initial % 2]
        data.append(({"early": x, "updated": later}, initial, cost, original.sum(axis=0), changes))
    all_cost = np.concatenate([base + change.sum(axis=0) for _, _, _, base, change in data], axis=-2)
    keep = direct.scores(np.concatenate([v[3] for v in data], axis=0))
    always, (op,) = direct.best_index(all_cost)
    models = {}
    for method in ("early", "updated"):
        key, model = (always, Edit("always", option=op)) if always < keep else (keep, Edit())
        for f in range(len(direct.FEATURES)):
            values = np.unique(np.concatenate([v[0][method][:, f] for v in data]))
            cuts = values[np.isfinite(values)][:-1]
            prefixes = []
            for obs, _, _, base, changes in data:
                x = obs[method][:, f]
                order = np.argsort(x, kind="stable")
                sums = np.concatenate((np.zeros_like(changes[:1]), np.cumsum(changes[order], axis=0)))
                prefixes.append((x[order], sums, base))
            for j in range(0, len(cuts), 32):
                c = cuts[j:j+32]
                worlds = []
                for sorted_x, sums, base in prefixes:
                    left = sums[np.searchsorted(sorted_x, c, side="right")]
                    worlds.append(base + np.stack((left, sums[-1] - left), axis=1))
                score, (k, side, option) = direct.best_index(np.concatenate(worlds, axis=-2))
                if score < key:
                    key = score
                    model = Edit(("left", "right")[side], f, float(c[k]), option)
        reached = []
        for obs, initial, cost, _, _ in data:
            final = model.apply(initial, obs[method])
            np.testing.assert_array_equal(initial % 2, final % 2)
            result = cost[np.arange(len(final)), np.searchsorted(IDS, final)].sum(axis=0)
            reached.append(result)
        np.testing.assert_allclose(direct.scores(np.concatenate(reached)), key, rtol=0, atol=2e-10)
        assert key <= keep
        models[method] = model
    return models


def train(root, seed, stage, bank, days):
    filename = root / direct.PROJECT / f"s{seed}" / "rules.csv"
    frozen = pd.read_csv(filename, float_precision="round_trip").query("stage==@stage and method=='sensor'").set_index("day")
    dates = np.unique(days)
    blocked = np.unique(np.r_[dates-1, dates, dates+1])
    past = bank[0][0].days
    models, records, cache = {}, [], {}
    for d in dates:
        row = frozen.loc[str(d)]
        feature = -1 if row.feature == "constant" else direct.FEATURES.index(row.feature)
        base = direct.Rule(feature, row.threshold, int(row.left), int(row.right))
        use = (past + 1 < d) & ~np.isin(past, blocked)
        assert row.n_dates == len(np.unique(past[use]))
        key = (base, use.tobytes())
        if key not in cache:
            cache[key] = historical_edits(bank, use, base)
        models[d] = (base, {"anchor": Edit(), **cache[key]})
        for name, choice in models[d][1].items():
            records.append(dict(seed=seed, stage=stage, day=str(d), method=name, dates=int(row.n_dates),
                                side=choice.side, feature=direct.FEATURES[choice.feature], threshold=choice.cut,
                                low_first=OPTIONS[choice.option, 0], high_first=OPTIONS[choice.option, 1]))
    return models, records


def live(study, case, stage, world, method, models):
    sample, following = responses(case)
    starts = np.where(case.code, 12+6*((case.code-1)//3), 120)
    initial = np.zeros(len(starts), int)
    chosen = initial.copy()
    visits = np.zeros((len(starts), 2), int)
    def decide(t, obs, log, base, goal, candidate, accepted):
        apply = (t == starts) & (candidate < base)
        feasible = np.where(accepted, candidate, base)
        for slot in range(2):
            rows = np.flatnonzero(t == starts + 2 + slot)
            if not len(rows):
                continue
            x = planner.features(np.stack([step[rows] for step in log[-3:]], axis=1),
                                 np.minimum(base, feasible)[rows], np.maximum(base, feasible)[rows])
            visits[rows, slot] += 1
            if slot == 0:
                np.testing.assert_array_equal(x, sample.x[rows])
                for j, r in enumerate(rows):
                    initial[r] = models[sample.days[r]][0].predict(x[j:j+1])[0]
                chosen[rows] = initial[rows]
            else:
                np.testing.assert_array_equal(x, following[rows, initial[rows] % 2])
                use_x = x if method == "updated" else sample.x[rows]
                for j, r in enumerate(rows):
                    edit = models[sample.days[r]][1][method]
                    chosen[r] = edit.apply(initial[r:r+1], use_x[j:j+1])[0]
        rows = np.flatnonzero((starts+2 <= t) & (t < starts+6))
        if len(rows):
            high = (chosen[rows] & (1 << (t-starts[rows]-2))) != 0
            apply[rows] = np.where(high, candidate[rows] > base[rows], candidate[rows] < base[rows])
        return apply
    trace, _ = planner.prior.pi.simulate(study, world, study.dates[stage], case.code, "both",
                                         initial_pulse=False, recovery_switch=decide)
    np.testing.assert_array_equal(visits, np.repeat((case.code > 0)[:, None], 2, axis=1))
    np.testing.assert_array_equal(chosen % 2, initial % 2)
    np.testing.assert_array_equal(trace, case.paths[chosen, np.arange(len(chosen))])
    return initial, chosen, trace


def run(root, seed, smoke):
    bank = [responses(planner.expanded.load(root, seed, w)) for w in direct.WORLDS]
    study = planner.prior.pi.HistoricalStudy(seed, root / PROJECT)
    metrics, choices, rules = [], [], []
    for stage in ("fit", "check"):
        cases = {w: planner.prior.load(root, seed, stage, w) for w in direct.WORLDS}
        dates = cases["raw"].day.astype("datetime64[D]")
        models, records = train(root, seed, stage, bank, dates)
        rules.extend(records)
        for world, case in cases.items():
            with np.load(root/direct.PROJECT/f"s{seed}"/f"{stage}_{world}_sensor.npz") as saved, np.load(
                    root/"e438_robust_flow_allocation"/f"s{seed}"/f"{stage}_{world}.npz") as tails:
                rows = np.arange(len(dates))
                for method in METHODS:
                    initial, masks, trace = live(study, case, stage, world, method, models)
                    np.testing.assert_array_equal(initial, saved["mask"])
                    before = np.where(case.code, 15+6*((case.code-1)//3), 120)
                    common = np.arange(120)[None, :] < before[:, None]
                    np.testing.assert_array_equal(trace[common], saved["trace"][common])
                    if method == "anchor":
                        np.testing.assert_array_equal(trace, saved["trace"])
                    ix = np.searchsorted(IDS, masks)
                    for key in ("carry", "nh4", "water"):
                        a, b = trace, case.neutral
                        if key != "carry":
                            a = np.concatenate((trace[:, :96], tails[key][ix, rows]), axis=1)
                            b = np.concatenate((case.neutral[:, :96], tails[f"neutral_{key}"]), axis=1)
                        aa, bb = [planner.contrast.physical(z).mean(axis=0) for z in (a, b)]
                        for j, end in enumerate((95, 120)):
                            metrics.append(dict(seed=seed, stage=stage, method=method, world=world,
                                                correction=key, end=end, **planner.balance.veto.stats(aa[j], bb[j])))
                    for i in rows:
                        choices.append(dict(seed=seed, stage=stage, method=method, world=world, day=case.day[i],
                                            member=case.member[i], initial=initial[i], mask=masks[i]))
                    if not smoke:
                        planner.prior.pi.publish(study.out / f"{stage}_{world}_{method}.npz", day=case.day,
                                                 member=case.member, initial=initial, mask=masks, trace=trace)
            if smoke:
                print(seed, "verified both sensor times, original plan, first command and trajectories", flush=True)
                return
        print(seed, stage, "verified", flush=True)
    for name, table in (("rules", rules), ("metrics", metrics), ("choices", choices)):
        pd.DataFrame(table).to_csv(study.out / f"{name}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.seed is not None:
        run(a.root, a.seed, a.smoke)
    else:
        for name in ("rules", "metrics", "choices"):
            table = pd.concat([pd.read_csv(a.root / PROJECT / f"s{s}" / f"{name}.csv") for s in range(10, 15)])
            table.to_csv(HERE / f"{name}.csv", index=False)
            if name == "metrics":
                table.groupby(["seed", "stage", "method", "correction"]).half.all().to_csv(HERE / "by_seed.csv")
