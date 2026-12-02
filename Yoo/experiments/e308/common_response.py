"""Exact retrospective optimum within the class of single trigger-time splits."""
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e306"))
from trigger_response import LIMIT, absolute_codes, trigger_features


@dataclass(frozen=True)
class Split:
    column: int
    cut: float
    left: int
    right: int

    def apply(self, data):
        option = self.left if self.column < 0 else np.where(
            data["features"][:, self.column] <= self.cut, self.left, self.right)
        return absolute_codes(data["request"], option)


def partitions(data, split):
    yield -1, 0.
    if split:
        active = np.concatenate([d["features"][d["request"] > 0] for d in data])
        for column in range(active.shape[1]):
            for cut in np.unique(active[:, column])[:-1]:
                yield column, float(cut)


def measured(data, ids):
    """IDs have dimensions candidates by dates. Return feasible gains for each plant."""
    cost = data["cost"][:, np.arange(len(data["request"])), ids].sum(axis=2)
    good = (cost[..., 1:] <= len(data["request"]) * LIMIT).all(axis=-1)
    pct = 100 * cost[..., 0] / data["volume"].sum(axis=1)[:, None]
    return np.where(good, pct, -np.inf)


def optimize(data, actions, split=True):
    options = np.array(list(product(actions, repeat=2)), dtype=int)
    best = -np.inf
    answer = None
    for column, cut in partitions(data, split):
        pairs = options[options[:, 0] == options[:, 1]] if column < 0 else options
        scores = []
        for d in data:
            side = True if column < 0 else d["features"][:, column] <= cut
            opt = np.where(side, pairs[:, :1], pairs[:, 1:])
            ids = absolute_codes(d["request"], opt)
            scores.append(measured(d, ids).min(axis=0))
        gains = np.min(scores, axis=0)
        i = int(np.argmax(gains))
        if gains[i] > best:
            best = gains[i]
            answer = Split(column, cut, *map(int, pairs[i]))
    assert answer is not None and best >= 0  # Cancellation always reproduces baseline.
    return answer, best


def probe():
    data = []
    for req in (np.array([4, 7, 0]), np.array([4, 4, 7])):
        x = np.array([[0, 2], [0, 0], [1, 1]])
        cost = np.zeros((2, 3, 22, 4))
        data.append(dict(request=req, features=x, cost=cost, volume=np.ones((2, 3)) * 100))
    for d in data:
        # Guarantee a positive optimum, with a water penalty for keeping every request.
        for i, code in enumerate(d["request"]):
            if code:
                d["cost"][:, i, code, :2] = (3, -1 if i == 1 else 4)
    rule, score = optimize(data, range(2))
    ref = 0.
    for col, cut, left, right in product(range(2), (-1, 0, 1, 2), range(2), range(2)):
        values = []
        for d in data:
            ids = [q if (left if f[col] <= cut else right) == 0 else 0
                   for q, f in zip(d["request"], d["features"], strict=True)]
            effects = np.array([np.mean([world[i, c] for i, c in enumerate(ids)], axis=0)
                                for world in d["cost"]])
            values.append(effects[:, 0].min() if (effects[:, 1:] <= LIMIT).all() else -np.inf)
        ref = max(ref, min(values))
    assert ref > 0 and rule.column >= 0
    np.testing.assert_allclose(score, ref)
    assert optimize(data, range(2), False)[1] == 0
