"""Match feasible past responses to the present before evaluating the remaining commands."""
import argparse
import importlib.util
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e500_feedback", HERE.parent / "e500" / "feedback.py")
feedback = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = feedback
spec.loader.exec_module(feedback)

PROJECT = "e502_balanced_response_costs"
MODES = {"equal": slice(None), "pre_balance": slice(0, 8),
         "response_balance": slice(8, 10), "full_balance": slice(None)}


def balance(offset):
    n, p = offset.shape
    gram = offset @ offset.T / p + np.eye(n)
    # On the simplex, the linear term of the uniform-weight penalty is constant.
    for size in range(n, 0, -1):
        for support in combinations(range(n), size):
            ix = np.array(support)
            u = np.linalg.solve(gram[np.ix_(ix, ix)], np.ones(size))
            if (u < 0).any():
                continue
            weights = np.zeros(n)
            weights[ix] = u / u.sum()
            grad = gram @ weights
            dual = weights @ grad
            if grad.min() >= dual - 1e-9:
                np.testing.assert_allclose(grad[ix], dual, rtol=0, atol=1e-8)
                return weights
    raise ArithmeticError("no simplex optimum")


class Study(feedback.Study):
    project = PROJECT
    methods = tuple(MODES)

    def __init__(self, root, seed):
        super().__init__(root, seed)
        self.weights = []
        self.checked = set()

    def feature_method(self, method):
        return "observed"

    def choose(self, method, date, stage, original, x):
        scores, counts = [], []
        bit = original % 2
        masks = feedback.IDS[feedback.IDS % 2 == bit]
        for world in feedback.pi.WORLDS:
            bank = self.banks[world, bit]
            near, offset = self.neighbors(bank, "observed", date, stage, x)
            if not len(near):
                return original, 0
            z = offset[:, MODES[method]]
            n = len(near)
            equal = np.full(n, 1/n)
            w = equal if method == "equal" else balance(z)
            imbalance = lambda v: np.square(v @ z).mean()
            objective = lambda v: imbalance(v) + np.square(v-equal).sum()
            assert (w >= 0).all() and abs(w.sum()-1) <= 1e-10
            assert objective(w) <= objective(equal)+1e-9
            key = (stage, world, method, n)
            if method != "equal" and key not in self.checked:
                sol = minimize(objective, equal, method="SLSQP", bounds=[(0, 1)]*n,
                               constraints=[dict(type="eq", fun=lambda v: v.sum()-1)],
                               options=dict(ftol=1e-12, maxiter=100))
                assert sol.success, sol.message
                np.testing.assert_allclose(w, sol.x, rtol=0, atol=1e-5)
                self.checked.add(key)
            self.weights.append(dict(stage=stage, cost_world=world, method=method, day=str(date),
                                     n=n, ess=1/(w@w), before=imbalance(equal), after=imbalance(w)))
            if method == "equal":
                cost = bank.delta[near].mean(0)
                volume = bank.volume[near].mean(0)
            else:
                cost = np.einsum("i,imhd->mhd", w, bank.delta[near])
                volume = w @ bank.volume[near]
            cost[..., 0] *= 100/volume
            scores.append((cost-feedback.prior.effect.stable.LIMIT)/feedback.prior.effect.stable.UNIT)
            counts.append(n)
        _, (j,) = feedback.prior.direct.best_index(np.concatenate(scores, axis=1))
        return int(masks[j]), min(counts)

    def live(self, case, stage, world, plan, method):
        start = len(self.weights)
        picks, trace = super().live(case, stage, world, plan, method)
        for row in self.weights[start:]:
            row["target_world"] = world
        if method == "equal":
            src = self.root / feedback.PROJECT / self.study.out.name
            with np.load(src / f"{stage}_{world}_observed.npz") as saved:
                np.testing.assert_array_equal(saved["mask"], picks)
                np.testing.assert_array_equal(saved["trace"], trace)
        return picks, trace


def collect(root):
    for name in ("metrics", "decisions", "weights"):
        table = pd.concat([pd.read_csv(root / PROJECT / f"s{s}" / f"{name}.csv").assign(seed=s)
                           for s in range(10, 15)])
        table.to_csv(HERE / f"{name}.csv", index=False)
        if name == "metrics":
            table.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE / "by_seed.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.seed is None:
        collect(args.root)
    else:
        study = Study(args.root, args.seed)
        study.run(args.pilot)
        if not args.pilot:
            pd.DataFrame(study.weights).to_csv(study.study.out / "weights.csv", index=False)
