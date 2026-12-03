"""Choose at 45 and 60 minutes using only matured, same-prefix donor trajectories."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e511"))
import calibrate as cal

fb = cal.fb
MASKS = cal.rescue.MASKS
METHODS = ("frozen", "flow", "water", "anticipate")
PROJECT = "e513_two_stage_delivery"


def preferred(score, eligible, default):
    selected = cal.best(score, eligible)
    assert default in eligible
    if all(s[selected] == s[default] for s in fb.prior.direct.scores(score)):
        return default
    return selected


def later_features(x45, flow, before, after):
    change = fb.water(after).astype(float) - fb.water(before).astype(float)
    supply = np.column_stack((x45, flow))
    return {"flow": supply, "water": np.column_stack((supply, change))}


class Study(cal.rescue.Study):
    project = PROJECT
    methods = METHODS

    def __init__(self, root, seed, pilot):
        self.pilot = pilot
        self.later = {}
        self.donor_cache = {}
        super().__init__(root, seed)

    def build(self, case, world):
        super().build(case, world)
        rows = np.flatnonzero(case.code)
        step = 15 + 6*((case.code[rows]-1)//3)
        for prefix in range(4):
            bit = prefix % 2
            bank = self.banks[world, bit]
            flow = case.paths[prefix, rows, step, 0]
            before, after = case.sensors[1+bit, rows], case.sensors[3+prefix, rows]
            np.testing.assert_array_equal(fb.water(after), case.paths[prefix, rows, step, 1:].astype(np.float32))
            x = later_features(bank.x["observed"], flow, before, after)
            self.later[world, prefix] = fb.Bank(bank.days, x, bank.delta, bank.volume)

    def forecast(self, banks, method, date, stage, x):
        costs, volumes, donors = [], [], []
        for bank in banks:
            near, _ = self.neighbors(bank, method, date, stage, x)
            if not len(near):
                return None
            costs.append(bank.delta[near].mean(0))
            volumes.append(bank.volume[near].mean(0))
            donors.append(near)
        return cal.scores(np.stack(costs), np.stack(volumes)), np.stack(volumes), donors

    def finish(self, method, date, stage, parent, prefix, x):
        masks = MASKS[MASKS % 2 == prefix % 2]
        default = (parent & ~3) | prefix
        banks = [self.later[w, prefix] for w in fb.pi.WORLDS]
        forecast = self.forecast(banks, method, date, stage, x)
        if forecast is None:
            return default, 0
        score, _, donors = forecast
        eligible = np.flatnonzero((masks % 4 == prefix) & (cal.COUNTS[masks ^ parent] <= 2))
        choice = preferred(score, eligible, np.searchsorted(masks, default))
        return int(masks[choice]), min(map(len, donors))

    def downstream(self, stage, parent, prefix, world, row):
        key = stage, parent, prefix, world, row
        bank = self.later[world, prefix]
        if key not in self.donor_cache:
            mask, _ = self.finish("water", bank.days[row], stage, parent, prefix, bank.x["water"][row])
            masks = MASKS[MASKS % 2 == prefix % 2]
            self.donor_cache[key] = bank.delta[row, np.searchsorted(masks, mask)]
        return self.donor_cache[key]

    def begin(self, method, date, stage, original, x):
        bit = original % 2
        masks = MASKS[MASKS % 2 == bit]
        banks = [self.banks[w, bit] for w in fb.pi.WORLDS]
        forecast = self.forecast(banks, "observed", date, stage, x)
        if forecast is None:
            return original, original, original, 0
        score, volumes, donors = forecast
        parent = cal.best(score, np.flatnonzero(np.isin(masks, fb.IDS)))
        eligible = np.flatnonzero(cal.COUNTS[masks ^ masks[parent]] <= 2)
        frozen = preferred(score, eligible, parent)
        choice = frozen
        if method == "anticipate":
            costs = np.array([[np.mean([self.downstream(stage, int(masks[parent]), bit+2*h, w, r)
                                        for r in near], axis=0) for h in (0, 1)]
                              for w, near in zip(fb.pi.WORLDS, donors)])
            h = preferred(cal.scores(costs, volumes), np.arange(2), (masks[frozen] >> 1) & 1)
            prefix = bit + 2*h
            if masks[frozen] % 4 != prefix:
                default = (int(masks[parent]) & ~3) | prefix
                choice = preferred(score, eligible[masks[eligible] % 4 == prefix], np.searchsorted(masks, default))
        return int(masks[parent]), int(masks[frozen]), int(masks[choice]), min(map(len, donors))

    def advance(self, method, date, stage, parent, at45, n, features, row):
        if not n or method == "frozen":
            return at45, 0
        key = "flow" if method == "flow" else "water"
        return self.finish(key, date, stage, parent, at45 % 4, features[key][row])

    def live(self, case, stage, world, plan, method):
        picks = plan.copy()
        provisional = plan.copy()
        finalize75 = getattr(self, "finalize75", None)
        at60_log = plan.copy() if finalize75 else None
        active = np.flatnonzero(case.code)
        steps = 15 + 6*((case.code-1)//3)
        dates = case.day.astype("datetime64[D]")
        for t in np.unique(steps[active]):
            rows = active[steps[active] == t]
            values, _, before = fb.observed_prefix(case, rows, t, plan)
            starts = [self.begin(method, dates[r], stage, int(plan[r]), x) for r, x in zip(rows, values)]
            prefix = np.array([v[2] % 4 for v in starts])
            flow = case.paths[prefix, rows, t, 0]
            after = case.sensors[3+prefix, rows]
            features = later_features(values, flow, before, after)
            for i, (r, (p, frozen, at45, n)) in enumerate(zip(rows, starts)):
                chosen, late_n = self.advance(method, dates[r], stage, p, at45, n, features, i)
                assert at45 % 4 == chosen % 4 and int(chosen ^ p).bit_count() <= 2
                if finalize75:
                    at60 = chosen
                    third = case.paths[at60 % 8, r, t+1]
                    change = third[1:].astype(np.float32).astype(float) - fb.water(after[i:i+1])[0].astype(float)
                    chosen = finalize75(method, dates[r], stage, p, at45, at60, n,
                                        features["water"][i], third[0], change)
                    assert chosen % 8 == at60 % 8 and int(chosen ^ p).bit_count() <= 2
                    at60_log[r] = at60
                provisional[r], picks[r] = at45, chosen
                self.audit.append(dict(stage=stage, world=world, method=method, day=case.day[r], member=case.member[r],
                                       step=t, step60=t+1, original=plan[r], parent=p, frozen=frozen, at45=at45,
                                       chosen=chosen, neighbors=n, late_neighbors=late_n, second_flow=flow[i],
                                       nh_change=features["water"][i,-2], do_change=features["water"][i,-1]))
                if finalize75:
                    self.audit[-1].update(at60=at60, third_flow=third[0], last_nh=change[0], last_do=change[1])
        trace = case.paths[picks, np.arange(len(plan))]
        if self.pilot:
            actual = self.closed_loop(case, stage, world, plan, method)
            expected_run = (provisional, picks, trace, at60_log) if finalize75 else (provisional, picks, trace)
            for got, expected in zip(actual, expected_run, strict=True):
                np.testing.assert_array_equal(got, expected)
        if method == "frozen":
            other = self.root/cal.PROJECT/self.study.out.name/f"{stage}_{world}_plain.npz"
            if other.exists():
                with np.load(other) as f:
                    np.testing.assert_array_equal(picks, f["mask"])
                    np.testing.assert_array_equal(trace, f["trace"])
        return picks, trace

    def closed_loop(self, case, stage, world, plan, method):
        start = np.where(case.code > 0, 12 + 6*((case.code-1)//3), 120)
        dates = case.day.astype("datetime64[D]")
        size = len(plan)
        parent, at45, picks = (plan.copy() for _ in range(3))
        count = np.zeros(size, int)
        common, x45 = np.zeros((size, 8)), np.zeros((size, 10))
        before = np.zeros((size, 2))
        middle = np.zeros((size, case.sensors.shape[-1]))
        finalize75 = getattr(self, "finalize75", None)
        if finalize75:
            x60 = np.zeros((size, 13))
            water60 = np.zeros((size, 2))
            at60_log = plan.copy()

        def control(t, obs, log, base, goal, candidate, accepted):
            action = (t == start) & (candidate < base)
            r = np.flatnonzero(t == start+2)
            if len(r):
                hist = np.stack([entry[r] for entry in log[-3:]], axis=1)
                other = np.where(accepted, candidate, base)
                low, high = np.minimum(base, other)[r], np.maximum(base, other)[r]
                flow = np.where(plan[r] % 2, high, low)
                common[r] = np.column_stack((fb.planner.features(hist, low, high), np.full(len(r), t), flow))
                before[r] = fb.water(obs[r])
            r = np.flatnonzero(t == start+3)
            if len(r):
                middle[r] = obs[r]
                np.testing.assert_array_equal(common[r,-1], log[-1][r,0])
                x45[r] = np.column_stack((common[r], fb.water(obs[r]).astype(float)-before[r]))
                for j in r:
                    parent[j], _, at45[j], count[j] = self.begin(method, dates[j], stage, int(plan[j]), x45[j])
                    picks[j] = at45[j]
            r = np.flatnonzero(t == start+4)
            if len(r):
                features = later_features(x45[r], log[-1][r,0], middle[r], obs[r])
                for i, j in enumerate(r):
                    picks[j], _ = self.advance(method, dates[j], stage, parent[j], at45[j], count[j], features, i)
                if finalize75:
                    x60[r], water60[r], at60_log[r] = features["water"], fb.water(obs[r]), picks[r]
            if finalize75:
                r = np.flatnonzero(t == start+5)
                last = fb.water(obs[r]).astype(float) - water60[r] if len(r) else []
                for i, j in enumerate(r):
                    picks[j] = finalize75(method, dates[j], stage, parent[j], at45[j], picks[j], count[j],
                                          x60[j], log[-1][j,0], last[i])
            r = np.flatnonzero((t >= start+2) & (t < start+6))
            if len(r):
                high = (picks[r] & (1 << (t-start[r]-2))) != 0
                action[r] = np.where(high, candidate[r] > base[r], candidate[r] < base[r])
            return action

        trace, _ = fb.pi.simulate(self.study, world, self.study.dates[stage], case.code, "both",
                                  initial_pulse=False, recovery_switch=control)
        return (at45, picks, trace, at60_log) if finalize75 else (at45, picks, trace)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if a.seed is not None:
        Study(a.root, a.seed, a.pilot).run(a.pilot)
    else:
        for name in ("metrics", "decisions"):
            table = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv").assign(seed=s) for s in range(10, 15)])
            table.to_csv(HERE/f"{name}.csv", index=False)
            if name == "metrics":
                table.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
