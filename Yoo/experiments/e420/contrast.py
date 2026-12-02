"""Fit a sequential policy to paired water and air outcomes under a two-action budget."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, kron

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e418"))
import rebound

prior = rebound.prior
capacity = prior.capacity
COUNTS = np.array([i.bit_count() for i in range(16)])
ALLOWED = np.flatnonzero(COUNTS <= 2)


def physical(trace):
    return np.stack([capacity.report.physical(trace, end) for end in capacity.ENDS], axis=-2)


@dataclass
class Prices:
    weights: np.ndarray
    score: float
    physical_weights: np.ndarray


def fit_prices(values, neutral, water):
    # Each row selects a probability distribution over schedules shared by both plants.
    costs = []
    for outcomes, base in zip(values, neutral):
        delta = (outcomes[ALLOWED] - base).copy()
        delta[..., 0] *= 100 / base[..., 0].mean(axis=0)
        costs.append(delta.transpose(1, 0, 2, 3))
    cost = np.stack(costs, axis=2)
    n, actions, worlds, ends, metrics = cost.shape
    limit = np.broadcast_to(capacity.LIMIT, (worlds, ends, metrics))
    air = np.zeros_like(limit, bool)
    air[..., 0] = True
    active = np.ones_like(air) if water else air
    matrix = cost[:, :, active].reshape(n * actions, -1).T / n
    ub = np.column_stack((matrix, -air[active].astype(float)))
    equal = hstack((kron(eye(n), np.ones((1, actions))), csr_matrix((n, 1))))
    objective = np.r_[np.zeros(n * actions), 1.]
    solution = linprog(objective, A_ub=ub, b_ub=limit[active], A_eq=equal, b_eq=np.ones(n),
                       bounds=[(0, None)] * (n * actions) + [(None, None)], method="highs")
    if solution.status == 2:
        return None
    assert solution.success, solution.message
    weights = np.zeros_like(limit)
    weights[active] = -solution.ineqlin.marginals
    np.testing.assert_allclose(weights[air].sum(), 1., atol=1e-8)
    assert weights.min() >= -1e-9
    scalar = np.einsum("nawem,wem->na", cost, weights)
    dual_value = scalar.min(axis=1).mean() - (weights * limit).sum()
    np.testing.assert_allclose(dual_value, solution.fun, atol=1e-7, rtol=0)
    per_unit = weights.copy()
    for wi, base in enumerate(neutral):
        per_unit[wi, :, 0] *= 100 / base[..., 0].mean(axis=0)
    return Prices(weights, -solution.fun, per_unit.sum(axis=0).ravel())


@dataclass
class Ridge:
    center: np.ndarray
    scale: np.ndarray
    intercept: np.ndarray
    weight: np.ndarray

    def predict(self, x):
        return ((x - self.center) / self.scale) @ self.weight + self.intercept


def regress(x, y):
    d = x.shape[-1]
    if not len(x):
        return Ridge(np.zeros(d), np.ones(d), np.zeros(8), np.zeros((d, 8)))
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.
    normalized = (x - center) / scale
    intercept = y.mean(axis=0)
    gram = normalized.T @ normalized + len(x) * .001 * np.eye(d)
    return Ridge(center, scale, intercept, np.linalg.solve(gram, normalized.T @ (y - intercept)))


def features(obs, actions, slot, prefix):
    base = rebound.features(obs, actions, slot)
    return np.concatenate((base, COUNTS[prefix][..., None]), axis=-1)


@dataclass
class Policy:
    prices: Prices | None
    models: dict

    def decide(self, slot, prefix, obs, actions):
        if self.prices is None:
            return np.zeros(prefix.shape, bool)
        raw = features(obs, actions, slot, prefix)
        difference = self.models[slot].predict(raw)
        return ((actions[..., 1] > actions[..., 0]) & (COUNTS[prefix] < 2)
                & (np.sum(difference * self.prices.physical_weights, axis=-1) < 0))


def reachable(actions, slot, prefix):
    allowed = np.full(actions.shape[1], COUNTS[prefix] < 2)
    for earlier in range(slot):
        width = 1 << earlier
        if prefix & width:
            parent = width - 1 + (prefix & (width - 1))
            allowed &= actions[parent, :, 1] > actions[parent, :, 0]
    return allowed


def fit(cases, keep, water, *, response_world=None):
    values = [physical(c.paths[:, keep]) for c in cases.values()]
    neutral = [physical(c.neutral[keep]) for c in cases.values()]
    prices = fit_prices(values, neutral, water)
    return fit_response(cases, keep, values, prices, response_world=response_world)


def fit_response(cases, keep, values, prices, *, response_world=None, target_factors=None):
    policy = Policy(prices, {})
    if prices is None:
        return policy
    if response_world is not None:
        values = [values[list(cases).index(response_world)]]
        cases = {response_world: cases[response_world]}
    observations = [c.sensors[:, keep] for c in cases.values()]
    actions = [c.actions[:, keep] for c in cases.values()]
    rows = np.arange(keep.sum())
    leaves = [np.broadcast_to(np.arange(16)[:, None], (16, len(rows))).copy() for _ in cases]
    for slot in reversed(range(4)):
        width = 1 << slot
        xs, ys = [], []
        for wi, (obs, action, outcome, leaf) in enumerate(zip(observations, actions, values, leaves)):
            for prefix in range(width):
                node = width - 1 + prefix
                valid = reachable(action, slot, prefix) & (action[node, :, 1] > action[node, :, 0])
                x = features(obs[node], action[node], slot, np.full(len(rows), prefix))
                difference = outcome[leaf[prefix + width], rows] - outcome[leaf[prefix], rows]
                if target_factors is not None:
                    difference = difference * target_factors[wi]
                xs.append(x[valid])
                ys.append(difference.reshape(len(rows), 8)[valid])
        policy.models[slot] = regress(np.concatenate(xs), np.concatenate(ys))
        for obs, action, leaf in zip(observations, actions, leaves):
            for prefix in range(width):
                node = width - 1 + prefix
                high = policy.decide(slot, np.full(len(rows), prefix), obs[node], action[node])
                leaf[prefix] = np.where(high, leaf[prefix + width], leaf[prefix])
    for c, leaf in zip(cases.values(), leaves):
        np.testing.assert_array_equal(route(policy, c, rows=np.flatnonzero(keep)), leaf[0])
    return policy


def route(policy, case, rows):
    prefix = np.zeros(len(rows), int)
    for slot in range(4):
        width = 1 << slot
        node = width - 1 + prefix
        prefix += width * policy.decide(slot, prefix, case.sensors[node, rows], case.actions[node, rows])
    assert (COUNTS[prefix] <= 2).all()
    return prefix
