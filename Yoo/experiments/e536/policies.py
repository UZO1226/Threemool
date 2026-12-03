"""Select a short sensor policy using full past trajectories of that policy."""
import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e530 import last
from e536.verify_signals import audit

seq, fb, guard = last.seq, last.fb, last.guard
PROJECT = "e536_direct_sensor_plans"
METHODS = ("fixed", "stale", "water", "all")


def signs(x, stage):
    if stage == 45:
        return x[..., 8], -x[..., 9], 2 * x[..., 2] - x[..., 7]
    if stage == 60:
        return x[..., 11], -x[..., 12], x[..., 7] - x[..., 10]
    return x[..., 14], -x[..., 15], x[..., 10] - x[..., 13]


def high(rule, state, default):
    if rule < 2:
        return rule
    value = state[rule - 2]
    return np.where(value == 0, default, value > 0).astype(int)


@lru_cache(None)
def completion(parent, prefix, slot, high_bit):
    """Fill uncommitted commands from the closest admissible parent schedule."""
    bit = 1 << slot
    allowed = seq.MASKS[(seq.MASKS % bit == prefix) & (seq.cal.COUNTS[seq.MASKS ^ parent] <= 2)]
    preferred = allowed[((allowed & bit) != 0) == bool(high_bit)]
    candidates = preferred if len(preferred) else allowed
    return min(map(int, candidates), key=lambda m: ((m ^ parent).bit_count(), m))


def command(parent, prefix, slot, rule, state):
    select = high(rule, state, (parent >> slot) & 1)
    return np.where(select, completion(parent, prefix, slot, 1), completion(parent, prefix, slot, 0))


class Study(last.Study):
    project = PROJECT
    methods = METHODS
    rule_counts = {"fixed": 2, "water": 4, "stale": 5, "all": 5}
    day_limits = {}

    def __init__(self, root, seed, pilot):
        self.plans = {}
        self.routes = {}
        super().__init__(root, seed, pilot)

    def donor_paths(self, world, parent, prefix, stale, r60, r75):
        key = world, parent, prefix, stale, r60, r75
        if key not in self.routes:
            x = self.later[world, prefix].x["water"]
            early = signs(x, 45)
            m60 = np.broadcast_to(command(parent, prefix, 2, r60, early if stale else signs(x, 60)), (len(x),))
            masks = np.empty(len(x), int)
            for p in np.unique(m60 % 8):
                idx = np.flatnonzero(m60 % 8 == p)
                after = self.last_banks[world, p].x["water"][idx]
                state = signs(after, 45 if stale else 75)
                masks[idx] = command(parent, p, 3, r75, state)
            assert np.all(masks % 8 == m60 % 8)
            if self.pilot:
                row = len(x) // 2
                def step(value, slot, rule, observed):
                    b = int(high(rule, observed, (parent >> slot) & 1))
                    chosen = [m for m in seq.MASKS if m % (1 << slot) == value and int(m ^ parent).bit_count() <= 2]
                    if not any(int(m >> slot) % 2 == b for m in chosen):
                        b = 1 - b
                    return value | (b << slot)
                first = step(prefix, 2, r60, signs(x[row], 45 if stale else 60))
                after = self.last_banks[world, first].x["water"][row]
                assert step(first, 3, r75, signs(after, 45 if stale else 75)) == masks[row]
            bank_masks = seq.MASKS[seq.MASKS % 2 == prefix % 2]
            self.routes[key] = np.searchsorted(bank_masks, masks)
        return self.routes[key]

    def select_candidate(self, method, date, stage, costs, volumes, counts):
        score = seq.cal.scores(costs, volumes)
        violation, air = fb.prior.direct.scores(score)
        return min(range(len(air)), key=lambda i: (violation[i], air[i]))

    def start(self, method, date, stage, original, x):
        primary = guard.option.Study.begin(self, "flex", date, stage, original, x)
        parent, frozen, first, n = primary
        if not n:
            return primary
        proposal = seq.Study.begin(self, "anticipate", date, stage, original, x)
        assert primary[:2] == proposal[:2] and n == proposal[3]
        prefixes = [first % 4]
        if proposal[2] % 4 != prefixes[0]:
            prefixes.append(proposal[2] % 4)
        n_rules = self.rule_counts[method]
        options = sorted(product(prefixes, range(n_rules), range(n_rules)),
                         key=lambda o: (int(o[1] >= 2) + int(o[2] >= 2), o[0] != prefixes[0], o[1:]))
        costs, volumes, counts = [], [], []
        for world in fb.pi.WORLDS:
            bank = self.banks[world, original % 2]
            near, _ = self.neighbors(bank, "observed", date, stage, x, self.day_limits.get(method, 5))
            columns = np.array([self.donor_paths(world, parent, p, method == "stale", a, b)[near]
                                for p, a, b in options])
            counts.append(len(near))
            costs.append(bank.delta[near, columns].mean(axis=1))
            volumes.append(bank.volume[near].mean(0))
        best = self.select_candidate(method, date, stage, np.stack(costs), np.stack(volumes), counts)
        p, a, b = options[best]
        key = method, date, stage, parent, p, tuple(x)
        assert self.plans.setdefault(key, (a, b)) == (a, b)
        return parent, frozen, first if p == prefixes[0] else proposal[2], n

    def begin(self, method, date, stage, original, x):
        return guard.Study.begin(self, method, date, stage, original, x)

    def advance(self, method, date, stage, parent, at45, n, features, row):
        if not n:
            return at45, 0
        x = features["water"][row]
        prefix = at45 % 4
        a, _ = self.plans[method, date, stage, parent, prefix, tuple(x[:10])]
        state = signs(x, 45 if method == "stale" else 60)
        return int(command(parent, prefix, 2, a, state)), n

    def finalize75(self, method, date, stage, parent, at45, at60, n, x60, flow, change):
        if not n:
            return at60
        _, b = self.plans[method, date, stage, parent, at45 % 4, tuple(x60[:10])]
        x = np.r_[x60, flow, change]
        return int(command(parent, at60 % 8, 3, b, signs(x, 45 if method == "stale" else 75)))

    def live(self, case, stage, world, plan, method):
        before = len(self.audit)
        picks, trace = seq.Study.live(self, case, stage, world, plan, method)
        for record in self.audit[before:]:
            record.update(rule60=-1, rule75=-1)
        by_row = {(r["day"], r["member"]): r for r in self.audit[before:]}
        for t in np.unique([r["step"] for r in by_row.values()]):
            rows = np.flatnonzero((case.code > 0) & (15 + 6 * ((case.code-1)//3) == t))
            inputs = fb.observed_prefix(case, rows, t, plan)[0]
            for row, x in zip(rows, inputs):
                r = by_row[case.day[row], case.member[row]]
                if r["neighbors"]:
                    date = np.datetime64(case.day[row], "D")
                    a, b = self.plans[method, date, stage, r["parent"], r["at45"] % 4, tuple(x)]
                    r.update(rule60=a, rule75=b)
                    if method == "fixed":
                        for mask, rule, slot in ((r["at60"], a, 2), (r["chosen"], b, 3)):
                            assert rule < 2 and completion(r["parent"], mask % (1 << slot), slot, rule) == mask
        return picks, trace


def collect(root):
    def table(name):
        return pd.concat([pd.read_csv(root / PROJECT / f"s{s}" / f"{name}.csv",
                                      float_precision="round_trip") for s in range(10, 15)],
                         keys=range(10, 15), names=["source_seed", "row"]).reset_index(level=0)
    metrics, log = table("metrics"), table("decisions")
    np.testing.assert_array_equal(metrics.source_seed, metrics.seed)
    metrics.drop(columns="source_seed").to_csv(HERE / "metrics.csv", index=False)
    log = log.rename(columns={"source_seed": "seed"})
    log.to_csv(HERE / "decisions.csv", index=False)
    audit(root, log).to_csv(HERE / "sensor_changes.csv", index=False)
    guard.verify(root, HERE, PROJECT, METHODS, [("fixed", m) for m in METHODS[1:]])
    guard.six_conditions(metrics).to_csv(HERE / "six_conditions.csv", index=False)
    metrics.groupby(["seed", "method", "stage"]).half.all().unstack().to_csv(HERE / "by_seed.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    if args.seed is None:
        collect(args.root)
    else:
        Study(args.root, args.seed, args.pilot).run(args.pilot)
