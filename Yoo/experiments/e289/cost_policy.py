"""Select an airflow profile from its predicted daily air and water effects."""
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e287"))
from day_costs import (HistoricalStudy, PROJECT as LABEL_PROJECT, STARTS, STAGES, WORLDS,
                       choose, daily_labels, evaluate, fit_head, head_digest, park, publish)

PROJECT = "e289_profile_response"
MODES = ("agreement", "average", "pooled", "classification")
PENALTY = .001


def responses(cost, volume):
    delta = cost[:, 1:] - cost[:, :1]
    y = delta.copy()
    y[:, :, 0] = np.divide(-100 * delta[:, :, 0], volume[:, None],
                           out=np.zeros_like(delta[:, :, 0]), where=volume[:, None] > 0)
    y[:, :, 3] /= 95
    assert np.isfinite(y).all()
    return y


def select(predictions, agreement):
    # Dimensions are estimator, operating state, nonneutral profile, physical quantity.
    if agreement:
        saving = predictions[..., 0].min(axis=0)
        water = predictions[..., 1:].max(axis=0)
    else:
        expected = predictions.mean(axis=0)
        saving, water = expected[..., 0], expected[..., 1:]
    eligible = (saving > 0) & (water <= [0., 0., .05]).all(axis=2)
    votes = np.where(eligible, saving, -np.inf)
    return np.column_stack([np.zeros(len(saving)), votes]).argmax(axis=1)


def predict(obs, model, mode):
    if mode == "classification":
        return choose(dict(mu=model["class_mu"], sd=model["class_sd"], matrix=model["class_matrix"]), obs.astype(float))
    x = (obs.astype(float) - model["mu"]) / model["sd"]
    coef = model["pooled"][None] if mode == "pooled" else model["separate"]
    values = (x @ coef[:, :-1] + coef[:, None, -1]).reshape(len(coef), len(x), 3, 4)
    return select(values, mode == "agreement")


def regression(x, y):
    target = y.reshape(len(x), -1)
    alpha = len(x) * PENALTY
    fit = Ridge(alpha=alpha, fit_intercept=True, solver="cholesky").fit(x, target)
    matrix = np.vstack([fit.coef_.T, fit.intercept_])
    # Solve augmented least squares independently including the unpenalized intercept.
    design = np.column_stack([x, np.ones(len(x))])
    reg = np.column_stack([np.eye(x.shape[1]) * np.sqrt(alpha), np.zeros(x.shape[1])])
    check = np.linalg.lstsq(np.vstack([design, reg]),
                            np.vstack([target, np.zeros((len(reg), target.shape[1]))]), rcond=None)[0]
    np.testing.assert_allclose(design @ matrix, design @ check, atol=1e-9, rtol=1e-10)
    return matrix


def training(root, study, world, anchor):
    episodes = park.choices.old.all_episodes(study.dates["fit"], 5)
    sensors, hidden = [], []

    def parent(obs, t):
        assert t == STARTS[len(sensors)]
        sensors.append(obs.copy())
        hidden.append(study.head.hidden(obs))
        return choose(anchor, hidden[-1])

    trace = evaluate(study, study.envs[world], episodes, "soft_actor", anchor, select_profile=parent)
    old = root / "e286_paired_profiles" / f"s{study.seed}/fit" / world / "soft_actor.npz"
    with np.load(old) as previous:
        for key, value in trace.items():
            np.testing.assert_array_equal(value, previous[key])
    with np.load(root / LABEL_PROJECT / f"s{study.seed}" / f"training_{world}_visited.npz") as labels:
        assert labels["anchor_digest"].item() == head_digest(anchor)
        np.testing.assert_array_equal(labels["day"], np.tile(trace["day"], len(STARTS)))
        np.testing.assert_array_equal(labels["member"], np.tile(trace["member"], len(STARTS)))
        np.testing.assert_array_equal(labels["step"], np.repeat(STARTS, len(episodes)))
        np.testing.assert_array_equal(labels["hidden"], np.concatenate(hidden))
        y = responses(labels["day_cost"], labels["volume"])
        eligible, weights = daily_labels(labels["day_cost"], labels["volume"])
        ok = (y[:, :, 0] > 0) & (y[:, :, 1:] <= [0., 0., .05]).all(axis=2)
        np.testing.assert_array_equal(ok, eligible[:, 1:])
        np.testing.assert_array_equal(select(y[None], True), weights.argmax(axis=1))
    return np.concatenate(sensors).astype(float), y, weights


def learn(root, study):
    with np.load(root / "e286_paired_profiles" / f"s{study.seed}/head_soft_actor.npz") as f:
        anchor = dict(f)
    parts = [training(root, study, w, anchor) for w in WORLDS]
    x, y, weights = [np.concatenate(values) for values in zip(*parts)]
    assert x.shape == (840, 11) and y.shape == (840, 3, 4)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd[sd == 0] = 1.
    z = (x - mu) / sd
    grouped = np.stack([regression(z[i:i+420], y[i:i+420]) for i in (0, 420)])
    cls = fit_head(x, weights)
    model = dict(mu=mu, sd=sd, separate=grouped, pooled=regression(z, y),
                 class_mu=cls["mu"], class_sd=cls["sd"], class_matrix=cls["matrix"])
    publish(study.out / "model.npz", **model)
    return model


def rollout(study, world, episodes, mode, model):
    sensors = []

    def decide(obs, t):
        assert t == STARTS[len(sensors)]
        sensors.append(obs.copy())
        return predict(obs, model, mode)

    trace = evaluate(study, study.envs[world], episodes, mode, None, select_profile=decide)
    trace["decision_obs"] = np.stack(sensors, axis=1)
    return trace
