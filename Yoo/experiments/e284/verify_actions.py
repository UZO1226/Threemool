"""Audit first-day forecasts, prospective excess and physical commands with original predictors."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import prospective
from feedback import HistoricalStudy, observer, park
from verify_feedback import predict_members
from darrow_env import BatchEnv, Dynamics


class IndependentBrakes:
    def __init__(self, model):
        self.cut = park.brake(model)
        self.hold = park.brake(model)

    def __call__(self, obs, env, cut, hold):
        return self.cut(obs, cut, env)[0], self.hold(obs, hold, env)[0]


class MeasuredEnv(BatchEnv):
    def reset(self, episodes):
        self.measured = []
        return super().reset(episodes)

    def step(self, action):
        output = super().step(action)
        self.measured.append(output[0][:, :5].copy())
        return output


def cost(x):
    return np.stack([x[..., 0] > 4., x[..., 2:].max(axis=-1) > 2., x[..., 0].astype(float)], axis=-1)


def verify_excess(predictions, measured, trace, upper):
    steps, _, n, _ = predictions.shape
    selected = np.where(trace["allowed"].T[:, :, None], predictions[:, 0], predictions[:, 1])
    prior_residual = np.zeros((steps, n, 5))
    prior_residual[1:] = measured[:-1].astype(float) - selected[:-1]
    next_water = np.clip(predictions + prior_residual[:, None], 0., upper.astype(np.float32)).astype(np.float32)
    ref_after_step = np.clip(measured + (predictions[:, 2] - selected),
                             0., upper.astype(np.float32)).astype(np.float32)
    np.testing.assert_array_equal(ref_after_step[:, :, 0], trace["estimated_nh4"].T)
    np.testing.assert_array_equal(ref_after_step[:, :, 2:].max(axis=-1), trace["estimated_do"].T)
    completed = cost(measured) - cost(ref_after_step)
    prior = np.zeros((steps, n, 3))
    prior[1:] = np.cumsum(completed[:-1], axis=0)
    limit = np.zeros((steps, 1, 3))
    limit[:, 0, 2] = .05*np.arange(1, steps+1)
    for index, name in ((0, "cut_excess"), (1, "hold_excess")):
        projected = prior + (cost(next_water[:, index]) - cost(next_water[:, 2])) - limit
        np.testing.assert_array_equal(np.maximum(0., projected).swapaxes(0, 1), trace[name])


def verify(results):
    study = HistoricalStudy(10, results/"e284_prospective")
    episodes = park.choices.old.all_episodes(study.dates["fit"][:1], 5)
    fast = observer(results)
    slow = Dynamics(results/"e282_sensor_mapping/raw/corrected.pkl")
    plant = MeasuredEnv(study.days, Dynamics(results/"e198/prefix108/surrogate.pkl"))
    for method in prospective.METHODS:
        reference = prospective.simulate(study, study.envs["refit"], episodes, fast, method)
        predictions = []

        def original(dynamics, water, exo, zone, previous):
            prediction = predict_members(dynamics, water.astype(float), exo, zone, previous)
            predictions.append(prediction.reshape(3, len(episodes), 5).copy())
            return prediction

        with (patch.object(prospective, "forecast", original),
              patch.object(prospective, "brakes", lambda model: (IndependentBrakes(model), park.brake(model)))):
            archived = prospective.simulate(study, plant, episodes, slow, method)
        for k in archived:
            np.testing.assert_array_equal(archived[k], reference[k])
        verify_excess(np.stack(predictions), np.stack(plant.measured), archived, slow.hi)
        print(method, "475 transitions: all forecasts' implied excess, chosen flows and water reproduced;",
              int(archived["extra_hold"].sum()), "additional holds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    verify(parser.parse_args().results)
