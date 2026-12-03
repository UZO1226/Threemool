"""Use the realized two-stage continuation of historical recipients to choose at 45 minutes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e530 import last

guard, seq, fb = last.guard, last.seq, last.fb
PROJECT = "e535_three_stage_rollout"
METHODS = ("existing", "rollout", "stable", "primary", "proposal")


class Study(last.Study):
    project = PROJECT
    methods = METHODS

    def __init__(self, root, seed, pilot):
        self.completed = {}
        self.route_costs = {}
        super().__init__(root, seed, pilot)

    def continuation(self, stage, parent, at45, world, row):
        prefix = at45 % 4
        key = stage, parent, prefix, world, row
        if key not in self.completed:
            bank = self.later[world, prefix]
            date = bank.days[row]
            at60, _ = super().advance("both", date, stage, parent, at45, 1, bank.x, row)
            after = self.last_banks[world, at60 % 8]
            # The after-state was observed on this donor under these three commands.
            chosen = self.final("water", date, stage, parent, at60, after.x["water"][row])
            masks = seq.MASKS[seq.MASKS % 2 == prefix % 2]
            assert chosen % 8 == at60 % 8 and chosen in masks
            self.completed[key] = bank.delta[row, np.searchsorted(masks, chosen)]
        return self.completed[key]

    def start(self, method, date, stage, original, x):
        if method == "existing":
            return super().start("both", date, stage, original, x)
        primary = guard.option.Study.begin(self, "flex", date, stage, original, x)
        if method == "primary":
            return primary
        proposal = seq.Study.begin(self, "anticipate", date, stage, original, x)
        assert primary[:2] == proposal[:2] and primary[3] == proposal[3]
        if method == "proposal":
            return proposal
        parent, _, at45, count = primary
        if not count or at45 % 4 == proposal[2] % 4:
            return primary
        key = stage, date, original, tuple(x)
        if key not in self.route_costs:
            days, effects, volumes = [], [], []
            for world in fb.pi.WORLDS:
                bank = self.banks[world, original % 2]
                near, _ = self.neighbors(bank, "observed", date, stage, x)
                days.append(bank.days[near])
                volumes.append(bank.volume[near])
                effects.append(np.array([[self.continuation(stage, parent, action, world, row)
                                          for action in (at45, proposal[2])] for row in near]))
            self.route_costs[key] = list(guard.scenarios(days, effects, volumes))
        scores = self.route_costs[key]
        if method == "stable" and count < 2:
            return primary
        accept = guard.stable_choice(scores if method == "stable" else scores[:1], 0, 1)
        return proposal if accept else primary

    def begin(self, method, date, stage, original, x):
        return guard.Study.begin(self, method, date, stage, original, x)

    def advance(self, method, *args):
        return super().advance("both", *args)

    def finalize75(self, method, *args):
        return super().finalize75("both", *args)

    def live(self, case, stage, world, plan, method):
        picks, trace = seq.Study.live(self, case, stage, world, plan, method)
        if method == "existing":
            other = self.root / last.PROJECT / self.study.out.name / f"{stage}_{world}_both.npz"
            with np.load(other) as ref:
                np.testing.assert_array_equal(picks, ref["mask"])
                np.testing.assert_array_equal(trace, ref["trace"])
        return picks, trace


def collect(root):
    def table(name):
        return pd.concat([pd.read_csv(root / PROJECT / f"s{s}" / f"{name}.csv",
                                      float_precision="round_trip").assign(seed=s) for s in range(10, 15)])
    metrics, decisions = table("metrics"), table("decisions")
    metrics.to_csv(HERE / "metrics.csv", index=False)
    decisions.to_csv(HERE / "decisions.csv", index=False)
    guard.verify(root, HERE, PROJECT, METHODS, [("existing", m) for m in METHODS[1:]])
    guard.six_conditions(metrics).to_csv(HERE / "six_conditions.csv", index=False)
    metrics.groupby(["seed", "method", "stage"]).half.all().unstack().to_csv(HERE / "by_seed.csv")
    counts = []
    for group, logs in decisions.groupby(["seed", "stage", "world"]):
        def arm(name):
            return logs[logs.method == name].set_index(["day", "member"]).sort_index()
        primary, proposal = arm("primary"), arm("proposal")
        for method in ("existing", "rollout", "stable"):
            d = arm(method)
            assert primary.index.equals(proposal.index) and d.index.equals(primary.index)
            use = d.at45 == proposal.at45
            assert (use | (d.at45 == primary.at45)).all()
            for field in ("at60", "chosen", "second_flow", "third_flow", "last_do", "last_nh"):
                np.testing.assert_array_equal(d[field], np.where(use, proposal[field], primary[field]))
            changed = proposal.second_flow != primary.second_flow
            counts.append(dict(seed=group[0], stage=group[1], world=group[2], method=method,
                               available=int(changed.sum()), selected=int((changed & use).sum())))
    pd.DataFrame(counts).to_csv(HERE / "gate_counts.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if a.seed is None:
        collect(a.root)
    else:
        Study(a.root, a.seed, a.pilot).run(a.pilot)
