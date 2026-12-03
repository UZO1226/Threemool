"""Certify common episode mixtures of two-stage guarded sensor policies."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e661 import sensor_tree as tree

cap, fb, policy = tree.cap, tree.fb, tree.policy
PARTITIONS = ("expanded", "sensor", "flow")
FIELDS = ("air_pct", "nh", "do", "mean_nh")
GROUP = ["scope", "seeds"]


def partitions(data, obs, later):
    first, second = cap.partitions(obs, later, "expanded")
    starts = [first]
    signals = pd.read_csv(HERE.parent/"e662/signals.csv").set_index(policy.KEY+policy.ID)
    gaps = signals.loc[pd.MultiIndex.from_frame(data.frame[policy.KEY+policy.ID]),
                       ["low_mid_flow", "mid_high_flow"]].to_numpy()
    for folder, inputs in (("e661", obs), ("e662/flow", np.column_stack((obs, gaps)))):
        rules = pd.read_csv(HERE.parent/folder/"rules.csv")
        final, = rules.query("mode=='joint' and cutoff==@cap.CUTOFF").itertuples()
        starts.append(tree.route(inputs, json.loads(final.tree)))
    return starts, second


def build(root):
    data, obs, _, _ = fb.prev.load(root)
    starts, second = partitions(data, obs, fb.cluster.histories(root, data)[1])
    conditions, blocks = [], []
    for key, rows in data.frame.groupby(policy.KEY).indices.items():
        costs = data.delta[rows].copy()
        costs[..., 0] *= 100 / data.neutral[rows, :, 0].mean(axis=0)
        values = np.concatenate([cap.scores(x[rows], second[rows], costs) for x in starts])
        blocks.append(values.reshape(len(values), -1).T)
        conditions.extend((*key, end, field) for end in policy.first.ENDS for field in FIELDS)
    index = pd.DataFrame(conditions, columns=policy.KEY+["end", "field"])
    return index, np.concatenate(blocks)


def solve(payoff):
    """Price every policy against the dual of a restricted mixture problem."""
    m, n = payoff.shape
    selected = [int(payoff.max(axis=0).argmin())]
    while True:
        columns = payoff[:, selected]
        k = len(selected)
        result = linprog(np.r_[np.zeros(k), 1.], A_ub=np.c_[columns, -np.ones(m)], b_ub=np.zeros(m),
                         A_eq=[np.r_[np.ones(k), 0.]], b_eq=[1.], bounds=[(0,None)]*k+[(None,None)],
                         method="highs-ds", options={"dual_feasibility_tolerance": 1e-9,
                                                     "primal_feasibility_tolerance": 1e-9})
        if not result.success:
            raise RuntimeError(result.message)
        p = result.x[:-1]
        q = -result.ineqlin.marginals
        price = q @ payoff
        lower, upper = price.min(), (columns @ p).max()
        if upper-lower < 1e-7 and (upper<=1e-8 or lower>1e-8):
            assert min(p.min(), q.min())>=-1e-8
            np.testing.assert_allclose([sum(p),sum(q)], 1, atol=1e-8)
            return np.array(selected), p, q, upper, lower
        entering = int(price.argmin())
        if entering in selected:
            raise ArithmeticError((lower, upper, result.message))
        selected.append(entering)


def run(root, pilot):
    index, physical = build(root)
    limit = index.field.map(dict(zip(FIELDS, policy.LIMIT))).to_numpy()
    scale = index.field.map(dict(zip(FIELDS, policy.SCALE))).to_numpy()
    norm = (physical-limit[:,None])/scale[:,None]
    bounds, mixtures, certificates = [], [], []
    seeds = (11,) if pilot else range(10,15)
    for size in range(1, len(seeds)+1):
        for subset in combinations(seeds, size):
            for scope in ("fit", "check", "both"):
                use = index.seed.isin(subset) & ((index.stage==scope) | (scope=="both"))
                matrix = np.ascontiguousarray(norm[use])
                selected,p,q,hi,lo = solve(matrix)
                info = dict(scope=scope, seeds="|".join(map(str,subset)), size=size)
                single = matrix.max(axis=0).min()
                assert hi<=single+1e-8
                positive = p>0
                bounds.append(info|dict(single=single<=1e-8, feasible=hi<=1e-8, upper=hi, lower=lo,
                                        single_violation=single, support=positive.sum()))
                for k,v in zip(selected[positive],p[positive]):
                    mixtures.append(info|dict(partition=PARTITIONS[k//4096], table=k%4096, weight=v))
                expected = physical[use][:,selected]@p
                certificates.append(index.loc[use].assign(**info, expected=expected, dual=q))
    table = pd.DataFrame(bounds)
    for col in ("single", "feasible"):
        print(col,table.loc[table[col]].groupby("scope")["size"].max().to_dict(), flush=True)
    if not pilot:
        table.to_csv(HERE/"bounds.csv", index=False)
        pd.DataFrame(mixtures).to_csv(HERE/"weights.csv", index=False)
        pd.concat(certificates).to_csv(HERE/"conditions.csv", index=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.root,args.pilot)
