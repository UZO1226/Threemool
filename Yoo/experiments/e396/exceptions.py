"""Fewest changes from cut-only continuation that meet all four endpoint constraints."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e378"))
import directions

capacity = directions.old.capacity
NAMES = directions.MENUS["all"]
CUT = NAMES.index("cut")
MENUS = {"stop": ("cut", "off"), "raise": ("cut", "raise"), "both": ("cut", "both"),
         "stop_raise": ("cut", "off", "raise"), "stop_both": ("cut", "off", "both"),
         "raise_both": ("cut", "raise", "both"), "all": ("cut", "off", "raise", "both")}
LIMIT = np.array([-.5, 0., 0., .05])


def minimum(cost):
    # Column zero is the default. Every alternative is a change to that route.
    n, k, scenarios, _ = cost.shape
    delta = (cost[:, 1:] - cost[:, :1]).reshape(n*(k-1), -1)
    allowance = (LIMIT - cost[:, 0].sum(axis=0)).ravel()
    if np.all(allowance >= -1e-10):
        return np.zeros(n, dtype=int)
    exclusivity = np.repeat(np.eye(n), k-1, axis=1)
    constraints = [LinearConstraint(exclusivity, -np.inf, 1.),
                   LinearConstraint(delta.T, -np.inf, allowance)]
    result = milp(np.ones(len(delta)), integrality=np.ones(len(delta)),
                  bounds=Bounds(0, 1), constraints=constraints, options={"mip_rel_gap": 0.})
    if result.status == 2:
        return None
    assert result.success, result.message
    active = np.rint(result.x).astype(int).reshape(n, k-1)
    assert np.all(active.sum(axis=1) <= 1)
    pick = active @ np.arange(1, k)
    np.testing.assert_allclose(np.count_nonzero(pick), result.fun, atol=1e-7, rtol=0)
    assert np.all(cost[np.arange(n), pick].sum(axis=0) <= LIMIT + 1e-8)
    return pick


def test():
    rng = np.random.default_rng(396)
    for _ in range(36):
        costs = rng.integers(-4, 3, (4, 3, 2, 4)).astype(float)
        valid = [np.count_nonzero(p) for p in product(range(3), repeat=4)
                 if (costs[np.arange(4), p].sum(axis=0) <= LIMIT).all()]
        pick = minimum(costs)
        assert (pick is None) == (not valid)
        if valid:
            assert np.count_nonzero(pick) == min(valid)


def run(root):
    outcomes, changes, measured = [], [], []
    old = pd.read_csv(HERE.parent / "e392/bounds.csv").query(
        "prefix=='cut' and mode=='paired_member'").set_index(["seed", "stage"])
    fixed = pd.read_csv(HERE.parent / "e392/fixed.csv").query(
        "prefix=='cut' and arm=='cut'").groupby(["seed", "stage"]).half.all()
    for seed, stage in product(range(10, 15), ("fit", "check")):
        worlds = {}
        for world in ("raw", "refit"):
            day, member, code, arms = directions.load(root, seed, stage, world)
            with np.load(root/"e392_single_step_probe"/f"s{seed}"/stage/world/"cut.npz") as f:
                for field, expected in (("day",day), ("member",member), ("code",code)):
                    np.testing.assert_array_equal(f[field], expected)
                paths = f["paths"]
            np.testing.assert_array_equal(paths[CUT], arms["cut"])
            if worlds:
                for x, y in zip((day, member, code), identity):
                    np.testing.assert_array_equal(x, y)
            else:
                identity = (day, member, code)
            worlds[world] = (paths, arms["off"], capacity.contributions(paths, arms["off"]))
        cost = np.concatenate([w[2] for w in worlds.values()], axis=2)
        counts = {}
        for menu, names in MENUS.items():
            ids = np.array([NAMES.index(a) for a in names])
            indices = minimum(cost[:, ids])
            key = dict(seed=seed, stage=stage, menu=menu)
            feasible = indices is not None
            count = int(np.count_nonzero(indices)) if feasible else None
            counts[menu] = count
            assert (count == 0) == fixed.loc[(seed, stage)]
            outcomes.append(dict(**key, feasible=feasible, changes=count, active=int((code>0).sum())))
            if feasible:
                picks = ids[indices]
                exceptions = np.flatnonzero(picks != CUT)
                for i in exceptions:
                    assert code[i] and any(np.any(p[picks[i],i] != p[CUT,i]) for p,_,_ in worlds.values())
                    changes.append(dict(**key, day=day[i], member=member[i], choice=NAMES[picks[i]]))
                for world, (p, neutral, _) in worlds.items():
                    trace = p[picks, np.arange(len(day))]
                    for end in capacity.ENDS:
                        base = capacity.report.physical(neutral, end).mean(axis=0)
                        delta = capacity.report.physical(trace, end).mean(axis=0) - base
                        pct = -100*delta[0]/base[0]
                        assert pct >= .5-1e-8 and np.all(delta[1:] <= LIMIT[1:] + 1e-8)
                        measured.append(dict(**key, world=world, end=end, saving_pct=pct,
                                             **dict(zip(capacity.report.MEASURES,delta))))
        assert (counts["all"] is not None) == old.loc[(seed, stage), "half"]
        for c in counts.values():
            if c is not None:
                assert counts["all"] <= c
    cases = pd.DataFrame(outcomes)
    cases["changes"] = cases.changes.astype("Int64")
    cases.to_csv(HERE/"minimum_changes.csv", index=False)
    cases.groupby(["menu","seed"]).feasible.all().to_csv(HERE/"by_seed.csv")
    pd.DataFrame(changes).to_csv(HERE/"witness.csv", index=False)
    pd.DataFrame(measured).to_csv(HERE/"metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    test()
    run(args.root)
