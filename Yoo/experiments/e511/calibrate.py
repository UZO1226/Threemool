"""Estimate correction errors on earlier decisions before selecting up to two suffix edits."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e506"))
import rescue

fb = rescue.feedback
METHODS = ("parent", "plain", "edit", "rank")
PROJECT = "e511_calibrated_two_edits"
COUNTS = np.array([m.bit_count() for m in range(16)])


def scores(cost, volumes):
    # [world, mask, endpoint, physical metric] -> [mask, world*endpoint, normalized metric]
    normalized = cost.copy()
    normalized[..., 0] *= 100/volumes[:, None, :]
    normalized = (normalized-fb.prior.effect.stable.LIMIT)/fb.prior.effect.stable.UNIT
    return np.concatenate(list(normalized), axis=1)


def best(score, indices):
    _, (i,) = fb.prior.direct.best_index(score[indices])
    return int(indices[i])


def groups(score, masks):
    parent = best(score, np.flatnonzero(np.isin(masks, fb.IDS)))
    distance = COUNTS[masks ^ masks[parent]]
    ranked = np.full(len(masks), -1, int)
    for edits in (1, 2):
        ix = np.flatnonzero(distance == edits)
        if len(ix):
            ranked[ix] = 3*edits
            ranked[best(score, ix)] += 1
    return parent, distance, ranked


class Study(rescue.Study):
    project = PROJECT
    methods = METHODS

    def __init__(self, root, seed, live_check):
        self.live_check = live_check
        self.errors = []
        self.by_date = {}
        self.offsets = {}
        super().__init__(root, seed)

    def predicted(self, stage, date, bit, x):
        costs, volumes, counts = [], [], []
        for world in fb.pi.WORLDS:
            bank = self.banks[world, bit]
            near, _ = self.neighbors(bank, "observed", date, stage, x)
            if not len(near):
                return None
            assert (bank.days[near]+1 < date).all()
            costs.append(bank.delta[near].mean(0))
            volumes.append(bank.volume[near].mean(0))
            counts.append(len(near))
        return np.stack(costs), np.stack(volumes), min(counts)

    def day_residuals(self, stage, date, bit, wi):
        key = stage, date, bit, wi
        if key not in self.by_date:
            world = fb.pi.WORLDS[wi]
            bank = self.banks[world, bit]
            masks = rescue.MASKS[rescue.MASKS%2 == bit]
            per_group = {}
            for r in np.flatnonzero(bank.days == date):
                past = self.predicted(stage, date, bit, bank.x["observed"][r])
                if past is None:
                    continue
                cost, volumes, _ = past
                p, distance, ranked = groups(scores(cost, volumes), masks)
                error = bank.delta[r]-cost[wi]
                error = error-error[p]
                for kind, labels in (("edit", distance), ("rank", ranked)):
                    for g in np.unique(labels[distance <= 2]):
                        chosen = (labels == g) & (distance > 0) & (distance <= 2)
                        if chosen.any():
                            per_group.setdefault((kind, int(g)), []).append(error[chosen].mean(0))
            self.by_date[key] = {k: np.mean(v, axis=0) for k, v in per_group.items()}
        return self.by_date[key]

    def offsets_for(self, stage, date, bit, wi):
        key = stage, date, bit, wi
        if key not in self.offsets:
            bank = self.banks[fb.pi.WORLDS[wi], bit]
            test = np.array(self.study.dates[stage], dtype="datetime64[D]")
            blocked = np.unique(np.r_[test-1, test, test+1])
            eligible = np.unique(bank.days[(bank.days+1 < date) & ~np.isin(bank.days, blocked)])
            combined = {}
            for past_day in eligible:
                for group, residual in self.day_residuals(stage, past_day, bit, wi).items():
                    combined.setdefault(group, []).append(residual)
            self.offsets[key] = {g: (np.sum(v, axis=0)/(len(v)+1), len(v)) for g, v in combined.items()}
        return self.offsets[key]

    def selection(self, method, date, stage, original, x, report_world=None):
        bit = original%2
        masks = rescue.MASKS[rescue.MASKS%2 == bit]
        forecast = self.predicted(stage, date, bit, x)
        if forecast is None:
            return original, 0, original, 0, {}
        cost, volumes, count = forecast
        score = scores(cost, volumes)
        p, distance, ranked = groups(score, masks)
        support = []
        eligible = np.flatnonzero(distance <= 2)
        if method == "parent":
            return int(masks[p]), count, int(masks[p]), 0, {}
        if method != "plain":
            labels = ranked if method == "rank" else distance
            for wi in range(len(fb.pi.WORLDS)):
                correction = self.offsets_for(stage, date, bit, wi)
                days = np.zeros(len(masks), int)
                for j in eligible:
                    if j == p:
                        continue
                    entry = correction.get((method, int(labels[j])))
                    if entry is not None:
                        adjustment, days[j] = entry
                        cost[wi, j] += adjustment
                support.append(days)
            score = scores(cost, volumes)
        choice = best(score, eligible)
        if all(v[choice] == v[p] for v in fb.prior.direct.scores(score)):
            choice = p
        assert int(distance[choice]) <= 2
        days = min(s[choice] for s in support) if support else 0
        report = {}
        if report_world is not None:
            for depth in (1, 2):
                first = np.flatnonzero(ranked == 3*depth+1)
                if len(first):
                    j = first.item()
                    report[int(masks[j])] = cost[report_world, j]-cost[report_world, p]
        return int(masks[choice]), count, int(masks[p]), int(days), report

    def choose(self, method, date, stage, original, x):
        return self.selection(method, date, stage, original, x)[:2]

    def live(self, case, stage, world, plan, method):
        picks = plan.copy()
        wi = fb.pi.WORLDS.index(world)
        physical = fb.planner.contrast.physical(case.paths[rescue.MASKS])
        active = np.flatnonzero(case.code > 0)
        step = 15+6*((case.code-1)//3)
        for t in np.unique(step[active]):
            rows = active[step[active] == t]
            values, _, _ = fb.observed_prefix(case, rows, t, plan)
            for r, x in zip(rows, values):
                chosen, n, p, days, predictions = self.selection(method, np.datetime64(case.day[r], "D"),
                                                                  stage, int(plan[r]), x, wi)
                for mask, estimate in predictions.items():
                    actual = physical[np.searchsorted(rescue.MASKS, mask), r]-physical[np.searchsorted(rescue.MASKS, p), r]
                    for ei, end in enumerate((95, 120)):
                        residual = actual[ei]-estimate[ei]
                        self.errors.append(dict(stage=stage, world=world, method=method, day=case.day[r],
                                                member=case.member[r], depth=COUNTS[mask ^ p], mask=mask, parent=p,
                                                end=end, **dict(zip(("air","nh","do","mean_nh"), residual))))
                picks[r] = chosen
                self.audit.append(dict(stage=stage, world=world, method=method, day=case.day[r],
                                       member=case.member[r], step=t, original=plan[r], chosen=chosen, neighbors=n,
                                       reference=p, edits=COUNTS[chosen ^ p], correction_days=days))
        trace = case.paths[picks, np.arange(len(picks))]
        if method == "parent":
            with np.load(self.root/fb.PROJECT/self.study.out.name/f"{stage}_{world}_observed.npz") as f:
                np.testing.assert_array_equal(picks, f["mask"])
                np.testing.assert_array_equal(trace, f["trace"])
        if self.live_check:
            size = len(self.audit)
            out = fb.Study.live(self, case, stage, world, plan, method)
            np.testing.assert_array_equal(out[0], picks)
            np.testing.assert_array_equal(out[1], trace)
            del self.audit[size:]
        return picks, trace


def check():
    masks = rescue.MASKS[rescue.MASKS%2 == 1]
    dummy = np.zeros((len(masks), 4, 4))
    dummy[0, :, 0] = -1
    p, distance, ranked = groups(dummy, masks)
    assert masks[p] == 1
    for count in (1, 2):
        assert (ranked[distance == count] == 3*count+1).sum() == 1
    dummy[masks == 7, :, 0] = -2
    p, _, ranked = groups(dummy, masks)
    assert masks[p] == 1 and ranked[masks == 7].item() == 7

    # Only the sixth day's labels are available for calibrating the eighth day.
    # The held-out fourth day and adjacent dates have deliberately extreme outcomes.
    calendar = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-09"))
    days = np.repeat(calendar, 5)
    study = Study.__new__(Study)
    study.study = SimpleNamespace(dates={"fit": [str(calendar[3]), str(calendar[7])]})
    study.banks, study.by_date, study.offsets = {}, {}, {}
    for world in fb.pi.WORLDS:
        y = np.zeros((len(days), len(masks), 2, 4))
        y[days == calendar[5], np.flatnonzero(masks == 7)[0], :, 0] = 4
        y[np.isin(days, calendar[[2, 3, 4, 6, 7]]), 1:, :, 0] = 10000
        study.banks[world, 1] = fb.Bank(days, {"observed": np.zeros((len(days), 10))},
                                       y, np.full((len(days), 2), 100.))
    offsets = study.offsets_for("fit", calendar[7], 1, 0)
    for group, expected in ((("rank", 7), 2.), (("rank", 6), 0.), (("edit", 2), 2./3)):
        observed, num_days = offsets[group]
        assert num_days == 1
        np.testing.assert_allclose(observed[:, 0], expected, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(observed[:, 1:], 0.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    check()
    if a.check:
        print("ranking fixtures passed")
    elif a.seed is not None:
        study = Study(a.root, a.seed, a.pilot)
        study.run(a.pilot)
        if not a.pilot:
            pd.DataFrame(study.errors).to_csv(study.study.out/"errors.csv", index=False)
    else:
        for key in ("metrics", "decisions", "errors"):
            table = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{key}.csv").assign(seed=s) for s in range(10, 15)])
            table.to_csv(HERE/f"{key}.csv", index=False)
            if key == "metrics":
                table.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
