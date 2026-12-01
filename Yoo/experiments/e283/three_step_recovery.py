"""Skip unused candidates in Park's fixed three-step recovery computation."""
from types import MethodType

import numpy as np


def _recovery_air(guard, obs, env):
    _, limit = guard.recover
    state = np.asarray(obs[:, :5], dtype=float)
    inputs = env.x["exo"][:, env.t]
    fractions = env.x["frac"][:, env.t]
    ceiling = guard.dyn.hi
    output = np.full(len(obs), np.nan)

    def feasible(rows, candidates):
        # Each candidate first supplies its proposed flow, then maximum flow for two transitions.
        parent = np.repeat(rows, len(candidates))
        member = env.member[parent]
        water = state[parent]
        current_zone = np.tile(candidates, len(rows))[:, None] * fractions[parent]
        maximum_zone = guard.grid[-1] * fractions[parent]
        design = np.column_stack([water, inputs[parent], current_zone / 1000., env.prev_zone[parent] / 1000.])
        water = np.clip(water + guard._predict(design, member, 5), 0., ceiling)
        design = np.column_stack([water, inputs[parent], maximum_zone / 1000., current_zone / 1000.])
        water = np.clip(water + guard._predict(design, member, 5), 0., ceiling)
        # Original predicate: both the second and third next NH4 must be at or below the limit.
        ok = water[:, 0] <= limit
        remaining = np.flatnonzero(ok)
        if len(remaining):
            water = water[remaining]
            maximum_zone = maximum_zone[remaining] / 1000.
            design = np.column_stack([water, inputs[parent[remaining]], maximum_zone, maximum_zone])
            delta = guard._predict(design, member[remaining], 1)[:, 0]
            ok[remaining] = np.clip(water[:, 0] + delta, 0., ceiling[0]) <= limit
        return ok.reshape(len(rows), len(candidates))

    # A successful first grid point is already the minimum. Search every later candidate otherwise.
    first = feasible(np.arange(len(obs)), guard.grid[:1]).ravel()
    output[first] = guard.grid[0]
    unresolved = np.flatnonzero(~first)
    if len(unresolved) and len(guard.grid) > 1:
        candidates = guard.grid[1:]
        ok = feasible(unresolved, candidates)
        found = ok.any(axis=1)
        output[unresolved[found]] = candidates[ok[found].argmax(axis=1)]
    return output


def accelerate_recovery(guard, maximum_air):
    # A different horizon or grid retains Park's original implementation.
    if (guard.recover is not None and guard.recover[0] == 3 and len(guard.grid)
            and guard.grid[-1] == maximum_air and np.all(np.diff(guard.grid) > 0)):
        guard._recover_air = MethodType(_recovery_air, guard)
    return guard
