"""Combine fixed two-stage policies on a common observed PI response."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e372"))
from load_control import old_rule, seq


def majority(count, eligible):
    return 2 * count > eligible


def vote(item, selected, policies):
    shape = (2, selected.sum())
    starts = np.zeros(shape, int)
    conditional = np.full(shape, -1, int)
    unconditional = conditional.copy()
    for w in range(2):
        pre = item.base.x[w, selected]
        votes = np.stack([seq.predicate(p[0], pre) for p in policies])
        votes &= item.base.active[w, selected]
        starts[w] = votes.sum(axis=0)
        on = majority(starts[w], len(policies))
        if on.any():
            post = item.reaction[w, selected][on]
            assert np.isfinite(post).all()
            yes = np.stack([seq.predicate(p[1], post) for p in policies])
            conditional[w, on] = (yes & votes[:, on]).sum(axis=0)
            unconditional[w, on] = yes.sum(axis=0)
    active = majority(starts, len(policies))
    assert np.array_equal(conditional >= 0, active)
    assert np.array_equal(unconditional >= 0, active)
    acts = {}
    for name, counts, denom in (("starters", conditional, starts), ("all", unconditional, len(policies))):
        acts[name] = active.astype(int) + (active & majority(counts, denom))
    return acts, starts, conditional, unconditional


def run(root):
    assert majority(2, 3) and not majority(2, 5) and not majority(3, 6)
    rules = pd.read_csv(seq.HERE / "rules.csv", float_precision="round_trip").query("stage == 'fit'")
    original = pd.read_csv(seq.HERE / "decisions.csv").query("stage == 'fit'")
    assert not rules.duplicated(["seed", "fold"]).any()
    metrics, decisions = [], []
    for seed in range(10, 15):
        train, check = [seq.load(root, seed, st) for st in ("fit", "check")]
        weeks = pd.DatetimeIndex(train.base.day).to_period("W").astype(str).to_numpy()
        policies = []
        for _, row in rules[rules.seed == seed].iterrows():
            pol = old_rule(row)
            target = weeks == row.fold
            acts, *_ = vote(train, target, [pol])
            expected = seq.actions(train, target, pol)
            for a in acts.values():
                np.testing.assert_array_equal(a, expected)
            for w, world in enumerate(seq.s.WORLDS):
                records = original[(original.seed == seed) & (original.world == world)].set_index(["day", "member"])
                keys = [(str(d), i % 5) for i, d in enumerate(train.base.day) if target[i]]
                np.testing.assert_array_equal(records.loc[keys, "action"], expected[w])
            policies.append(pol)
        assert len(policies) == len(set(weeks)) == 12 and max(train.base.day) < min(check.base.day)
        acts, starts, yes, all_yes = vote(check, np.ones(len(check.base.day), bool), policies)
        for name, actions in acts.items():
            rows = []
            seq.evaluate(check, actions, seed, "check", rows)
            metrics.extend(dict(method=name, **r) for r in rows)
        for w, world in enumerate(seq.s.WORLDS):
            for i, d in enumerate(check.base.day):
                decisions.append(dict(seed=seed, world=world, day=d, member=i % 5,
                    starts=starts[w,i], starter_yes=yes[w,i], all_yes=all_yes[w,i],
                    starters=acts["starters"][w,i], all_voters=acts["all"][w,i]))
    frame = pd.DataFrame(metrics)
    frame.to_csv(HERE / "metrics.csv", index=False)
    pd.DataFrame(decisions).to_csv(HERE / "decisions.csv", index=False)
    seeds = frame.groupby(["method", "arm", "seed"])[["positive", "half"]].all()
    seeds.to_csv(HERE / "by_seed.csv")
    print(seeds.groupby(["method", "arm"]).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
