"""Enumerate common guarded schedules for the observed influent-load intervals."""
from functools import lru_cache
from itertools import product

import numpy as np

METHODS = ("raw", "refit", "maximin", "regret")
LIMIT = np.array([-.5, 0., 0., .05])
UNIT = np.array([.5, 15., 15., .05])


def boundaries(load):
    ordered = np.sort(load)
    edges = np.quantile(ordered, [.25,.5,.75])
    splits = np.searchsorted(ordered, edges, side="left")
    keep = (splits > 0) & (splits < len(ordered))
    _, first = np.unique(splits[keep], return_index=True)
    return edges[keep][first]


@lru_cache(maxsize=None)
def assignments(size, arms):
    return np.array(list(product(range(arms), repeat=size)))


def best(violation, secondary, tie):
    index = np.arange(len(violation))
    order = np.lexsort((index, np.round(tie,9), np.round(secondary,9), np.round(violation,9)))
    return order[0]


def allocate(groups, deltas, references):
    # Values are period contributions in percent air, minutes, minutes, and mg/L.
    n = len(groups)
    ng = int(groups.max())+1
    cubes = []
    for delta, neutral in zip(deltas,references):
        cell = delta.copy()/n
        cell[...,0] *= 100/neutral[:,:,0].mean(axis=0)
        cubes.append(np.stack([cell[groups==j].sum(0) for j in range(ng)]))
    grid = assignments(ng,deltas[0].shape[1])
    totals = np.stack([c[np.arange(ng),grid].sum(1) for c in cubes],axis=1)
    violation = np.maximum((totals-LIMIT)/UNIT,0.).max(axis=(2,3))
    saving = -totals[...,0].max(axis=2)
    worst = saving.min(axis=1)
    joint = violation.max(axis=1)
    source = [best(violation[:,i],-saving[:,i],np.zeros(len(grid))) for i in range(2)]
    ideal = saving[source, np.arange(2)]
    regret = np.maximum(ideal-saving,0.).max(axis=1)
    selected = [*source,best(joint,-worst,np.zeros(len(grid))),best(joint,regret,-worst)]
    stats = dict(raw_ideal=ideal[0],refit_ideal=ideal[1],raw_violation=violation[source[0],0],
                 refit_violation=violation[source[1],1],joint_violation=joint.min(),
                 joint_ties=(np.round(joint,9)==np.round(joint.min(),9)).sum(),n_rules=len(grid))
    lookup = {}
    for method, i in zip(METHODS, selected):
        lookup[method] = grid[i].copy()
        # Recompute selected values from individual historical trajectories.
        for w,(delta,neutral) in enumerate(zip(deltas,references)):
            actual = delta[np.arange(n), grid[i,groups]].mean(0)
            actual[:,0] *= 100/neutral[:,:,0].mean(0)
            np.testing.assert_allclose(actual,totals[i,w],rtol=0,atol=1e-8)
        stats[method+"_regret"] = regret[i]
        stats[method+"_min_pct"] = worst[i]
    assert stats["regret_regret"] <= stats["maximin_regret"] + 1e-8
    assert stats["maximin_min_pct"] >= stats["regret_min_pct"] - 1e-8
    return lookup,stats
