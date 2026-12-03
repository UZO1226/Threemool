"""Use the known feasible next flow to price changes to the remaining three commands."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e500_feedback", HERE.parent / "e500" / "feedback.py")
feedback = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = feedback
spec.loader.exec_module(feedback)


def signed_change(low, high, base):
    assert ((low == base) | (high == base)).all()
    return (high-base) + (low-base)


class Study(feedback.Study):
    project = "e503_known_next_delivery"
    methods = ("observed", "flow_neighbor", "price", "flow_neighbor_price")

    def feature_method(self, method):
        return "observed"

    def build(self, case, world):
        super().build(case, world)
        rows = np.flatnonzero(case.code)
        step = 15 + 6*((case.code[rows]-1)//3)
        for bit in (0, 1):
            low, high, _, _, base = case.actions[1+bit, rows].T
            spread = signed_change(low, high, base)
            np.testing.assert_array_equal(case.paths[bit, rows, step, 0], low)
            np.testing.assert_array_equal(case.paths[bit+2, rows, step, 0], high)
            bank = self.banks[world, bit]
            np.testing.assert_array_equal(bank.days, case.day[rows].astype("datetime64[D]"))
            bank.x["flow_neighbor"] = np.column_stack((bank.x["observed"], spread))

    def decision_inputs(self, values, case, rows, plan, base, candidate, accepted):
        signed = np.where(accepted[rows], candidate[rows]-base[rows], 0.)
        first = plan[rows] % 2
        low, high, _, _, recorded = case.actions[1+first, rows].T
        np.testing.assert_array_equal(base[rows], recorded)
        np.testing.assert_array_equal(signed, signed_change(low, high, recorded))
        return np.column_stack((values, signed))

    def choose(self, method, date, stage, original, x):
        bit = original % 2
        masks = feedback.IDS[feedback.IDS % 2 == bit]
        second = (masks >> 1) % 2
        relative = second - ((original >> 1) % 2)
        use_flow = method.startswith("flow_neighbor")
        key = "flow_neighbor" if use_flow else "observed"
        query = x if use_flow else x[:-1]
        scores, counts = [], []
        for world in feedback.pi.WORLDS:
            bank = self.banks[world, bit]
            near, _ = self.neighbors(bank, key, date, stage, query)
            if not len(near):
                return original, 0
            cost = bank.delta[near].mean(0)
            if method.endswith("price"):
                past_width = abs(bank.x["flow_neighbor"][near, -1])
                correction = .25*(abs(x[-1])-past_width.mean())*relative
                assert (correction[second == ((original >> 1) % 2)] == 0).all()
                cost[..., 0] += correction[:, None]
            cost[..., 0] *= 100/bank.volume[near].mean(0)
            scores.append((cost-feedback.prior.effect.stable.LIMIT)/feedback.prior.effect.stable.UNIT)
            counts.append(len(near))
        _, (j,) = feedback.prior.direct.best_index(np.concatenate(scores, axis=1))
        return int(masks[j]), min(counts)

    def live(self, case, stage, world, plan, method):
        picks, trace = super().live(case, stage, world, plan, method)
        if method == "observed":
            src = self.root / feedback.PROJECT / self.study.out.name
            with np.load(src / f"{stage}_{world}_observed.npz") as f:
                np.testing.assert_array_equal(picks, f["mask"])
                np.testing.assert_array_equal(trace, f["trace"])
        return picks, trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.seed is not None:
        Study(args.root, args.seed).run(args.pilot)
    else:
        for name in ("metrics", "decisions"):
            table = pd.concat([pd.read_csv(args.root / Study.project / f"s{s}" / f"{name}.csv").assign(seed=s)
                               for s in range(10, 15)])
            table.to_csv(HERE / f"{name}.csv", index=False)
            if name == "metrics":
                table.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE / "by_seed.csv")
