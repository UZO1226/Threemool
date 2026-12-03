"""Use the first measured water response to decide whether to allow a third high command."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import extend_history as history

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e500_feedback", HERE.parent / "e500" / "feedback.py")
feedback = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = feedback
spec.loader.exec_module(feedback)

PROJECT = "e506_conditional_third_delivery"
METHODS = ("two", "three", "rising", "water")
MASKS = np.sort(np.r_[feedback.IDS, history.EXTRA])


def decisions(cost, masks, increase):
    allowed = np.flatnonzero(np.isin(masks, feedback.IDS))
    _, (index,) = feedback.prior.direct.best_index(cost[allowed])
    narrow = allowed[index]
    _, (broad,) = feedback.prior.direct.best_index(cost)
    # Equal objectives should keep the narrow proposal and the previous command count.
    scores = feedback.prior.direct.scores(cost)
    if all(s[broad] == s[narrow] for s in scores):
        broad = narrow
    water = np.maximum(cost[..., 1:].max(axis=(1, 2)), 0)
    air = cost[..., 0].max(1)
    improve = (water[narrow] > 1e-10 and water[broad] < water[narrow]-1e-10
               and air[broad] <= max(0., air[narrow])+1e-10)
    return dict(two=narrow, three=broad, rising=broad if increase else narrow,
                water=broad if improve else narrow)


class Study(feedback.Study):
    methods = METHODS
    project = PROJECT
    masks = MASKS

    def feature_method(self, method):
        return "observed"

    def build(self, case, world):
        parts, days, members, codes = [], [], [], []
        src = self.root / history.PROJECT / self.study.out.name / world
        for f in sorted(src.glob("batch_*.npz")):
            with np.load(f) as data:
                np.testing.assert_array_equal(data["masks"], history.EXTRA)
                parts.append(data["paths"])
                days.append(data["day"])
                members.append(data["member"])
                codes.append(data["code"])
        order = np.lexsort((np.concatenate(members), np.concatenate(days)))
        for values, key in ((days, "day"), (members, "member"), (codes, "code")):
            np.testing.assert_array_equal(np.concatenate(values)[order], getattr(case, key))
        case.paths[history.EXTRA] = np.concatenate(parts, axis=1)[:, order]
        super().build(case, world)

    def choose(self, method, date, stage, original, x):
        bit = original % 2
        masks = MASKS[MASKS % 2 == bit]
        scores, counts = [], []
        for world in feedback.pi.WORLDS:
            bank = self.banks[world, bit]
            near, _ = self.neighbors(bank, "observed", date, stage, x)
            if not len(near):
                return original, 0
            cost = bank.delta[near].mean(0)
            cost[..., 0] *= 100/bank.volume[near].mean(0)
            scores.append((cost-feedback.prior.effect.stable.LIMIT)/feedback.prior.effect.stable.UNIT)
            counts.append(len(near))
        selected = decisions(np.concatenate(scores, axis=1), masks, x[-2] > 0)
        return int(masks[selected[method]]), min(counts)

    def live(self, case, stage, world, plan, method):
        picks, trace = super().live(case, stage, world, plan, method)
        if method == "two":
            with np.load(self.root / feedback.PROJECT / self.study.out.name / f"{stage}_{world}_observed.npz") as f:
                np.testing.assert_array_equal(picks, f["mask"])
                np.testing.assert_array_equal(trace, f["trace"])
        return picks, trace


def check_selection():
    masks = np.array([1, 7])
    c = np.zeros((2, 4, 4))
    assert all(v == 0 for v in decisions(c, masks, True).values())
    c[0, 0, 1] = 1
    assert decisions(c, masks, False) == dict(two=0, three=1, rising=0, water=1)
    c[1, 0, 0] = .2
    assert decisions(c, masks, True) == dict(two=0, three=1, rising=1, water=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--check-selection", action="store_true")
    args = p.parse_args()
    check_selection()
    if args.check_selection:
        print("conditional admission fixtures verified")
    elif args.seed is not None:
        Study(args.root, args.seed).run(args.pilot)
    else:
        for name in ("metrics", "decisions"):
            table = pd.concat([pd.read_csv(args.root / PROJECT / f"s{s}" / f"{name}.csv").assign(seed=s)
                               for s in range(10, 15)])
            table.to_csv(HERE / f"{name}.csv", index=False)
            if name == "metrics":
                table.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE / "by_seed.csv")
