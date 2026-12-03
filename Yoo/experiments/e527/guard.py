"""Test a past-date stability rule for selective mid-course control and its continuation."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e516 import option
from e520.verify_results import six_conditions, verify

seq = option.seq
fb = seq.fb
PROJECT = "e527_stable_proposal_gate"
METHODS = ("baseline", "always", "early", "late", "always_late", "both")
ROBUST_LATE = ("late", "always_late", "both")


def scenarios(days, costs, volumes):
    """Align a removed calendar date across plants, including each neutral denominator."""
    def average(keep):
        cost = np.stack([v[k].mean(0) for v, k in zip(costs, keep)])
        air = np.stack([v[k].mean(0) for v, k in zip(volumes, keep)])
        return seq.cal.scores(cost, air)
    yield average([np.ones(len(d), bool) for d in days])
    if min(map(len, days)) < 2:
        return
    for removed in np.unique(np.concatenate(days)):
        yield average([d != removed for d in days])


def stable_choice(scores, old, proposed):
    for score in scores:
        violation, air = fb.prior.direct.scores(score)
        if (violation[proposed], air[proposed]) >= (violation[old], air[old]):
            return False
    return True


class Study(option.Study):
    project = PROJECT
    methods = METHODS

    def __init__(self, root, seed, pilot):
        super().__init__(root, seed, pilot)
        self.late_cache = {}
        self.start_cache = {}

    def robust_finish(self, stage, date, parent, prefix, x):
        key = stage, date, parent, prefix, tuple(x)
        if key in self.late_cache:
            return self.late_cache[key]
        bit = prefix % 2
        masks = seq.MASKS[seq.MASKS % 2 == bit]
        banks = [self.later[w, prefix] for w in fb.pi.WORLDS]
        old, count = self.finish("water", date, stage, parent, prefix, x)
        if count >= 2:
            near = [self.neighbors(bank, "water", date, stage, x)[0] for bank in banks]
            days = [b.days[n] for b, n in zip(banks, near)]
            costs = [b.delta[n] for b, n in zip(banks, near)]
            volumes = [b.volume[n] for b, n in zip(banks, near)]
            score = np.concatenate(list(scenarios(days, costs, volumes)), axis=1)
            allowed = np.flatnonzero((masks % 4 == prefix) & (seq.cal.COUNTS[masks ^ parent] <= 2))
            old = int(masks[seq.preferred(score, allowed, np.searchsorted(masks, old))])
        self.late_cache[key] = (old, count)
        return old, count

    def donor(self, robust, stage, parent, prefix, world, row):
        if not robust:
            return self.downstream(stage, parent, prefix, world, row)
        bank = self.later[world, prefix]
        m, _ = self.robust_finish(stage, bank.days[row], parent, prefix, bank.x["water"][row])
        masks = seq.MASKS[seq.MASKS % 2 == prefix % 2]
        return bank.delta[row, np.searchsorted(masks, m)]

    def start(self, method, date, stage, original, x):
        base = super().begin("flex", date, stage, original, x)
        if method in ("baseline", "late"):
            return base
        alternate = seq.Study.begin(self, "anticipate", date, stage, original, x)
        assert base[:2] == alternate[:2] and base[3] == alternate[3]
        if method in ("always", "always_late"):
            return alternate
        parent, _, primary, count = base
        proposal = alternate[2]
        if count < 2 or primary % 4 == proposal % 4:
            return base
        days, costs, volumes = [], [], []
        for w in fb.pi.WORLDS:
            bank = self.banks[w, original % 2]
            near, _ = self.neighbors(bank, "observed", date, stage, x)
            days.append(bank.days[near])
            volumes.append(bank.volume[near])
            costs.append(np.array([[self.donor(method == "both", stage, parent, m % 4, w, row)
                                    for m in (primary, proposal)] for row in near]))
        return alternate if stable_choice(scenarios(days, costs, volumes), 0, 1) else base

    def begin(self, method, date, stage, original, x):
        key = method, date, stage, original, tuple(x)
        if key not in self.start_cache:
            self.start_cache[key] = self.start(method, date, stage, original, x)
        return self.start_cache[key]

    def advance(self, method, date, stage, parent, at45, n, features, row):
        if not n:
            return at45, 0
        x = features["water"][row]
        if method in ROBUST_LATE:
            return self.robust_finish(stage, date, parent, at45 % 4, x)
        return self.finish("water", date, stage, parent, at45 % 4, x)

    def live(self, case, stage, world, plan, method):
        picks, trace = seq.Study.live(self, case, stage, world, plan, method)
        if method in ("baseline", "always"):
            project, ref = (option.PROJECT, "flex") if method == "baseline" else (seq.PROJECT, "anticipate")
            with np.load(self.root / project / self.study.out.name / f"{stage}_{world}_{ref}.npz") as f:
                np.testing.assert_array_equal(picks, f["mask"])
                np.testing.assert_array_equal(trace, f["trace"])
        return picks, trace


def check():
    d = [np.array([1, 2]), np.array([2, 3])]
    costs = [np.zeros((2, 2, 2, 4)) for _ in d]
    volumes = [np.full((2, 2), 100.) for _ in d]
    for c in costs:
        c[:, 1, :, 0] = -4.
    costs[0][0, 1, :, 0] = 1.
    sc = list(scenarios(d, costs, volumes))
    assert len(sc) == 4 and stable_choice(sc[:1], 0, 1) and not stable_choice(sc, 0, 1)


def collect(root):
    def table(name):
        return pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/f"{name}.csv", float_precision="round_trip").assign(seed=s) for s in range(10,15)])
    metrics, decisions = table("metrics"), table("decisions")
    metrics.to_csv(HERE/"metrics.csv", index=False)
    decisions.to_csv(HERE/"decisions.csv", index=False)
    verify(root, HERE, PROJECT, METHODS, [("baseline", m) for m in METHODS[1:]])
    metrics.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
    six_conditions(metrics).to_csv(HERE/"six_conditions.csv", index=False)
    sets = pd.read_csv(HERE.parent/"e525"/"sets.csv", dtype={"rows": str}).fillna({"rows": ""})
    changes = []
    for (seed, stage), group in decisions.groupby(["seed","stage"]):
        selected = {m: set() for m in METHODS}
        for world in fb.pi.WORLDS:
            name = f"{stage}_{world}"
            with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{name}.npz") as f:
                day, member, code, paths = (f[k] for k in ("day","member","code","paths"))
            r = np.flatnonzero(code)
            step = 15 + 6*((code[r]-1)//3)
            order = list(zip(day[r], member[r]))
            def observed(m):
                keep = group[(group.method == m) & (group.world == world)].set_index(["day","member"]).loc[order]
                np.testing.assert_allclose(keep.second_flow, paths[keep.at45, r, step, 0], rtol=0, atol=1e-8)
                return keep
            base, alt = observed("baseline"), observed("always")
            for m in METHODS:
                d = observed(m)
                assert ((d.at45 == base.at45) | (d.at45 == alt.at45)).all()
                if m in ("baseline","late","always","always_late"):
                    np.testing.assert_array_equal(d.at45, (base if m in ("baseline","late") else alt).at45)
                with np.load(root/PROJECT/f"s{seed}"/f"{name}_{m}.npz") as f:
                    np.testing.assert_array_equal(f["mask"][r]%4, d.at45%4)
                    trace = f["trace"]
                    for row, end, mask in zip(r, step+1, d.at45):
                        np.testing.assert_array_equal(trace[row,:end], paths[mask,row,:end])
                selected[m].update(r[np.asarray(d.second_flow != base.second_flow)])
        options = [set(map(int, s.split())) for s in sets.query("seed==@seed and stage==@stage").rows]
        for m, picks in selected.items():
            changes.append(dict(seed=seed, stage=stage, method=m, changed=len(picks),
                                minimum_sets=len(options), contained=sum(s <= picks for s in options)))
    pd.DataFrame(changes).to_csv(HERE/"early_changes.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    check()
    if a.seed is None:
        collect(a.root)
    else:
        Study(a.root, a.seed, a.pilot).run(a.pilot)
