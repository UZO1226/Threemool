"""Learn one-split historical day weights for a common, constrained aeration schedule."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"e291"))
from prescribe import objective


def morning_features(agent, observations):
    sensor = np.asarray(observations, dtype=float)
    assert sensor.ndim == 2 and sensor.shape[1] == 11 and np.isfinite(sensor).all()
    # Thresholds must use exactly the same score when a morning is evaluated on its own.
    score = np.array([agent.next_feasibility(agent.obs_normalizer(row[None])).item() for row in sensor])
    assert score.shape == (len(sensor),) and np.isfinite(score).all()
    return np.column_stack((sensor, score))


def choose(weights, cost, volume):
    """Apply a single historical weighting rule to both plants' four physical effects."""
    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1e-12, rtol=0)
    assert (weights >= 0).all() and (volume > 0).all()
    effects = np.einsum("qd,wdcm->wqcm", weights, cost)
    base = np.einsum("qd,wd->wq", weights, volume)
    ids = objective(effects, base)
    gain = 100 * effects[:,np.arange(len(ids)),ids,0] / base
    return ids, gain.min(axis=0)


@dataclass
class Split:
    column: int
    threshold: float
    left: np.ndarray
    right: np.ndarray

    def leaf(self, x):
        return self.left if self.column < 0 or x[self.column] <= self.threshold else self.right


def eligible_splits(features, structure, estimation):
    x, est = features[structure], features[estimation]
    for column in range(x.shape[1]):
        for threshold in np.unique(np.quantile(x[:,column], [.25,.5,.75])):
            left = x[:,column] <= threshold
            estimate_left = est[:,column] <= threshold
            n_left, n_right = left.sum(), (~left).sum()
            if min(n_left,n_right,estimate_left.sum(),(~estimate_left).sum()) < 7:
                continue
            yield column, threshold, left, estimate_left


def partition(features, structure, estimation, structure_cost, structure_volume, criterion):
    """Only the structure half's outcomes enter split selection."""
    root = Split(-1, 0., estimation, estimation)
    n = len(structure)
    if criterion == "decision":
        uniform = np.full((1,n), 1/n)
        _, parent = choose(uniform, structure_cost, structure_volume)
        best = parent.item()
    elif criterion == "prediction":
        outcomes = np.moveaxis(structure_cost, 1, 0).reshape(n,-1)
        varying = np.ptp(outcomes,axis=0) > 0
        response = outcomes[:,varying]
        response = (response - response.mean(axis=0)) / response.std(axis=0)
        best = 0.
    else:
        raise ValueError(criterion)

    for column, threshold, left, estimate_left in eligible_splits(features, structure, estimation):
        n_left, n_right = left.sum(), (~left).sum()
        if criterion == "decision":
            weights = np.stack([left/n_left, (~left)/n_right])
            _, gains = choose(weights, structure_cost, structure_volume)
            score = (n_left*gains[0]+n_right*gains[1])/n
        else:
            # Between-child sum of squares is the reduction in response SSE.
            difference = response[left].mean(axis=0)-response[~left].mean(axis=0)
            score = n_left*n_right/n * np.dot(difference,difference)
        if score > best + 1e-12:
            best = score
            root = Split(column,float(threshold),estimation[estimate_left],estimation[~estimate_left])
    return root


def week_samples(weeks, omitted_week=None):
    blocks = np.unique(weeks)
    if omitted_week is not None:
        if omitted_week not in blocks:
            raise ValueError("unknown omitted week")
        blocks = blocks[blocks != omitted_week]
    assert len(blocks)>=2
    for offset in range(len(blocks)):
        ordered = np.roll(blocks,-offset)
        middle = len(blocks)//2
        yield np.flatnonzero(np.isin(weeks,ordered[:middle])), np.flatnonzero(np.isin(weeks,ordered[middle:]))


def fit_splits(features, cost, volume, weeks, criterion, omitted_week=None):
    weeks = np.asarray(weeks)
    assert weeks.shape == (len(features),)
    assert cost.shape == (2,len(weeks),22,4) and volume.shape == cost.shape[:2]
    assert np.isfinite(features).all()
    result = []
    for training,held in week_samples(weeks,omitted_week):
        result.append(partition(features,training,held,cost[:,training],volume[:,training],criterion))
    return result


def forest_weights(splits, queries, days):
    weights = np.zeros((len(queries), days))
    for i, query in enumerate(queries):
        for tree in splits:
            leaf = tree.leaf(query)
            weights[i,leaf] += 1 / (len(splits)*len(leaf))
    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1e-12, rtol=0)
    return weights
