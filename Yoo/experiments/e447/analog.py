"""Condition leaf actions on measured influent at the existing decision time."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e446"))
import grouped

project, direct, stable = grouped.project, grouped.direct, grouped.stable
PROJECT = "e447_influent_leaf_actions"
METHODS = ("recent", "inflow")


class Assignment:
    def __init__(self, bank, row, eligible_days, day, records, method):
        self.model = project.Model(direct.Rule(int(row.feature), row.threshold, int(row.left), int(row.right)),
                                   np.array(json.loads(row.center)), np.array(json.loads(row.scale)))
        self.bank = bank
        self.eligible = eligible_days
        self.day = day
        self.records = records
        self.method = method
        router = replace(self.model, rule=replace(self.model.rule, left=0, right=1))
        self.left = [router.predict(s.x) == 0 for s in bank]
        self.decisions = {}

    def reading(self, day, step):
        exo = self.records[str(day)]["exo"]
        return np.asarray(exo[step, [0, 4]] / [1000., 50.], dtype=np.float32).astype(float)

    def assign(self, step, query):
        rule = self.model.rule
        days = self.eligible
        chosen = days
        if len(days) > 8:
            if self.method == "recent":
                chosen = days[-8:]
            else:
                history = np.stack([self.reading(d, step) for d in days])
                scale = history.std(axis=0)
                scale[scale < 1e-8] = 1
                distance = np.square((history-query)/scale).sum(axis=1)
                chosen = days[np.argsort(distance, kind="stable")[:8]]
            selected = np.isin(self.bank[0].days, chosen)
            costs = grouped.menu_cost(self.bank, self.left, selected)
            best, (i, j) = direct.best_index(costs)
            original = tuple(np.searchsorted(direct.IDS, [rule.left, rule.right]))
            if direct.scores(costs[original]) != best:
                rule = replace(rule, left=int(direct.IDS[i]), right=int(direct.IDS[i if rule.feature<0 else j]))
            verify = []
            updated = replace(self.model, rule=rule)
            for sample in self.bank:
                indices = np.searchsorted(direct.IDS, updated.predict(sample.x[selected]))
                full = direct.contributions(sample, selected)
                verify.append(full[np.arange(len(indices)), indices].sum(axis=0))
            np.testing.assert_allclose(direct.scores(np.concatenate(verify)), best, rtol=0, atol=2e-10)
        return replace(self.model, rule=rule), chosen

    def predict(self, inputs):
        assert len(inputs) == 1
        step = int(inputs[0, 6])
        query = inputs[0, 7:]
        np.testing.assert_array_equal(query, self.reading(self.day, step))
        if step not in self.decisions:
            self.decisions[step] = self.assign(step, query)
        model, _ = self.decisions[step]
        return model.predict(inputs[:, :6])


def measured_inputs(step, obs, x):
    return np.column_stack((x, np.full(len(x), step), obs[:, [5, 9]]))


def run(root, seed, smoke):
    planner = direct.planner
    bank = [direct.extract(planner.expanded.load(root, seed, w)) for w in direct.WORLDS]
    np.testing.assert_array_equal(bank[0].days, bank[1].days)
    base = root/project.PROJECT/f"s{seed}"
    frozen = pd.read_csv(base/"rules.csv", float_precision="round_trip").set_index(["stage","day"])
    study = planner.prior.pi.HistoricalStudy(seed, root/PROJECT)
    details, metrics = [], []
    for stage in stable.STAGES:
        cases = {w: planner.prior.load(root, seed, stage, w) for w in stable.WORLDS}
        dates = np.unique(cases["raw"].day.astype("datetime64[D]"))
        blocked = np.unique(np.r_[dates-1, dates, dates+1])
        models = {}
        for day in dates:
            mature = np.unique(bank[0].days[(bank[0].days+1 < day) & ~np.isin(bank[0].days, blocked)])
            row = frozen.loc[stage, str(day)]
            assert len(mature) == row.n_dates
            models[day] = {m: Assignment(bank, row, mature, day, study.days, m) for m in METHODS}
        for w, case in cases.items():
            cell = stable.load(root, seed, stage, w)
            with np.load(base/f"{stage}_{w}_projection.npz") as prior:
                np.testing.assert_array_equal(prior["day"], cell.day)
                np.testing.assert_array_equal(prior["member"], cell.member)
                outcomes = {"pooled": (prior["mask"], prior["trace"])}
            for m in METHODS:
                ids, trace = direct.live(study, case, stage, w, models, m, measured_inputs)
                outcomes[m] = ids, trace
                if not smoke:
                    planner.prior.pi.publish(study.out/f"{stage}_{w}_{m}.npz", day=case.day, member=case.member,
                                             mask=ids, trace=trace)
            changed = np.count_nonzero((outcomes["recent"][1] != outcomes["inflow"][1]).any(axis=(1,2)))
            for m, (ids, trace) in outcomes.items():
                delta = cell.delta[np.arange(len(ids)), np.searchsorted(stable.MASKS, ids)].mean(axis=0)
                for j, endpoint in enumerate(stable.CONDITIONS):
                    d = delta[j]
                    saving = -100*d[0]/cell.air_base[j]
                    safe = bool((d[1:] <= stable.LIMIT[1:] + 1e-9).all())
                    metrics.append(dict(seed=seed, stage=stage, world=w, method=m, endpoint=endpoint,
                                        changed_paths=changed, saving_pct=saving, safe=safe, half=safe and saving>=.5-1e-9,
                                        **dict(zip(direct.MEASURES, d))))
            if smoke:
                assert any(c.decisions and len(c.eligible)>8 for pair in models.values() for c in pair.values())
                print(seed, stage, w, "verified observed influent, historical eligibility and two 120-step routes", flush=True)
                return
        for day, pair in models.items():
            assert set(pair["recent"].decisions) == set(pair["inflow"].decisions)
            for m, context in pair.items():
                for step, (decision, neighbors) in context.decisions.items():
                    q, n = context.reading(day, step)
                    details.append(dict(seed=seed, stage=stage, day=str(day), method=m, step=step,
                                        flow_scaled=q, ammonium_scaled=n, eligible=len(context.eligible),
                                        dates=",".join(map(str, neighbors)), left=decision.rule.left, right=decision.rule.right))
        print(seed, stage, "complete", flush=True)
    for name, data in (("metrics", metrics), ("neighbors", details)):
        pd.DataFrame(data).to_csv(study.out/f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10,15))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.seed is not None:
        run(args.root, args.seed, args.smoke)
    else:
        for name in ("metrics", "neighbors"):
            table = pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            table.to_csv(HERE/f"{name}.csv", index=False)
            if name == "metrics":
                table.query("endpoint in ['day','carry']").groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
