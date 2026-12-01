"""Feedback on estimated water-quality differences from an unattenuated FCSRL policy."""
import argparse
import copy
import fcntl
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "e281"))
from memory import HistoricalStudy, ROOT, STAGES, WORLDS, park, publish
from darrow_env import AIR_MAX, Dynamics
from three_step_recovery import accelerate_recovery

ARMS = ("cumulative", "last")
OBSERVER_SHA = "64c35517f104a4e91d5dae27709bf3ff7e81b30d61ab993d95c2697af2d0c28c"


def update_reference(measured, predicted_reference, predicted_factual, upper):
    # The subtraction precedes addition so identical predictions cancel exactly.
    return np.clip(measured + (predicted_reference - predicted_factual),
                   0., np.asarray(upper, dtype=np.float32)).astype(np.float32)


def water_cost(water):
    return np.column_stack([(water[:, 0] > 4).astype(float),
                            (water[:, 2:].max(axis=1) > 2).astype(float), water[:, 0]])


class WaterBudget:
    def __init__(self, n, method):
        if method not in ARMS:
            raise ValueError(method)
        self.method = method
        self.count = 0
        self.balance = np.zeros((n, 3))

    def allow(self):
        return ((self.balance[:, :2] <= 0).all(axis=1)
                & (self.balance[:, 2] <= .05 * self.count))

    def observe(self, measured, reference):
        self.observe_difference(water_cost(measured) - water_cost(reference))

    def observe_difference(self, cost):
        if self.method == "cumulative":
            self.balance += cost
            self.count += 1
        else:
            self.balance = cost
            self.count = 1


def forecast(dynamics, water, exo, zones, previous):
    # Each member predicts both actions, regardless of the plant used in the episode.
    n = len(water)
    member = np.repeat(np.arange(dynamics.n_members), n)
    args = [np.tile(np.asarray(x, dtype=float), (dynamics.n_members, 1))
            for x in (water, exo, zones, previous)]
    return dynamics.step(*args, member).reshape(dynamics.n_members, n, 5).mean(axis=0)


def observer(results):
    path = results / "e282_sensor_mapping/raw/corrected.pkl"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == OBSERVER_SHA
    return park.choices.trial.fast.FastDynamics(path)


def recovery_brake(model):
    return accelerate_recovery(park.brake(model), AIR_MAX)


@torch.no_grad()
def simulate(study, env, episodes, dynamics, method, scale=900, limit=None, guard_factory=recovery_brake,
             budget=None):
    obs = env.reset(episodes)
    estimated = obs[:, :5].copy()
    ref_air, ref_zone = env.prev_air.copy(), env.prev_zone.copy()
    if budget is None:
        budget = WaterBudget(len(obs), method)
    guard, reference_guard = (guard_factory(study.forecast) for _ in range(2))
    rows = {k: [] for k in ("air", "nh4", "max_do", "estimated_nh4", "estimated_do",
                            "allowed", "reference_air")}
    for t in range(limit if limit is not None else env.T):
        allowed = budget.allow()
        actor = study.agent.act_det(obs)[:, 0]
        reduced = park.choices.old.scale(actor, scale)
        proposal = np.where(allowed, reduced, actor)
        command, _ = guard(obs, proposal, env)
        air = park.action_to_air(command)

        ref_obs = obs.copy()
        ref_obs[:, :5] = estimated
        ref_obs[:, -1] = ref_air / AIR_MAX
        ref_env = copy.copy(env)
        ref_env.prev_zone, ref_env.prev_air, ref_env.state = ref_zone, ref_air, estimated
        ref_actor = study.agent.act_det(ref_obs)[:, 0]
        ref_command, _ = reference_guard(ref_obs, ref_actor, ref_env)
        ref_air = park.action_to_air(ref_command)
        frac = env.x["frac"][:, t]
        zone, next_ref_zone = frac * air[:, None], frac * ref_air[:, None]
        args = [np.concatenate(pair) for pair in ((obs[:, :5], estimated),
                (env.x["exo"][:, t], env.x["exo"][:, t]),
                (zone, next_ref_zone), (env.prev_zone, ref_zone))]
        factual_pred, ref_pred = np.split(forecast(dynamics, *args), 2)
        obs, _, _, _, info = env.step(command)
        np.testing.assert_array_equal(air, info["air"])
        estimated = update_reference(obs[:, :5], ref_pred, factual_pred, dynamics.hi)
        ref_zone = next_ref_zone
        budget.observe(obs[:, :5], estimated)
        if scale == 1000:
            np.testing.assert_array_equal(estimated, obs[:, :5])
            np.testing.assert_array_equal(ref_air, air)
            assert allowed.all()
        values = (air, env.state[:, 0], env.state[:, 2:].max(1),
                  estimated[:, 0], estimated[:, 2:].max(1), allowed, ref_air)
        for key, value in zip(rows, values):
            rows[key].append(value.copy())
    return dict(day=np.asarray([d for d, _ in episodes]), member=env.member.copy(),
                **{k: np.stack(v, axis=1) for k, v in rows.items()})


def toy():
    base = np.array([[4., 0., 1., 2., 1.]])
    for method in ARMS:
        b = WaterBudget(1, method)
        assert b.allow().item()
        b.observe(base + [[.02, 0., 0., .01, 0.]], base)
        assert not b.allow().item()
        b.observe(base, base)
        assert b.allow().item() == (method == "last")
        b.observe(base, base + [[.02, 0., 0., .01, 0.]])
        assert b.allow().item()
    # A known additive disturbance is shared by two independently driven linear plants.
    actual, ref, est = (np.array([[3., 2., 1., 1., 1.]]) for _ in range(3))
    for t in range(8):
        p, r = .5 * actual + .25, .5 * est + .75
        noise = 1. + (t % 2) / 4
        actual, ref = p + noise, .5 * ref + .75 + noise
        est = update_reference(actual, r, p, [10.]*5)
        np.testing.assert_array_equal(ref, est)


def verify_observer(study, dyn, results):
    """Cross-check the mean predictor against the original sklearn models at unequal flows."""
    source = Dynamics(results / "e282_sensor_mapping/raw/corrected.pkl")
    samples = [study.days[d] for d in study.dates["fit"][::3]]
    periods = [0, 31, 68]
    def rows(name, lag=0):
        return np.vstack([day[name][max(0, t-lag)] for day in samples for t in periods])

    water, exo = rows("state").astype(np.float32), rows("exo")
    zones, prev = rows("zone"), rows("zone", 1)
    predictions = []
    for scale in (.9, 1.):
        x = np.column_stack([water.astype(float), exo, scale*zones/1000., prev/1000.])
        independent = []
        for models in source.models:
            change = np.column_stack([component.predict(x) for component in models])
            independent.append(np.clip(water.astype(float) + change, 0., source.hi))
        expected = np.mean(independent, axis=0)
        result = forecast(dyn, water, exo, scale*zones, prev)
        np.testing.assert_array_equal(result, expected)
        predictions.append(expected)
    assert np.any(predictions[0] != predictions[1])
    print("independent sklearn member average verified at 12 states, two flows, five water variables", flush=True)


def probe(study, dyn):
    from memory import trajectory
    episodes = park.choices.old.all_episodes(study.dates["fit"][:1], 5)
    for w in WORLDS:
        env = study.envs[w]
        base = trajectory(study, env, episodes, "baseline", 1000, independent=True)
        unit = simulate(study, env, episodes, dyn, "cumulative", scale=1000)
        for k in ("day", "member", "air", "nh4", "max_do"):
            np.testing.assert_array_equal(base[k], unit[k])
        print(w, "unit scale matches 475 independent baseline transitions", flush=True)
    env = study.envs["raw"]
    original = simulate(study, env, episodes, dyn, "cumulative", limit=8)
    future = {d: dict(data) for d, data in study.days.items()}
    d = episodes[0][0]
    for k in ("state", "exo", "frac", "air", "zone"):
        future[d][k] = future[d][k].copy()
        future[d][k][8:] = 0.
    changed = type(env)(future, env.dyn)
    masked = simulate(study, changed, episodes, dyn, "cumulative", limit=8)
    for k in original:
        np.testing.assert_array_equal(original[k], masked[k])
    print("all first 8 decisions and outcomes invariant to replacing later inputs", flush=True)


def run(results, seed, testing, observer_only=False, stages=STAGES):
    toy()
    out = results / "e283_water_feedback"
    study = HistoricalStudy(seed, out)
    dyn = observer(results)
    if testing or observer_only:
        verify_observer(study, dyn, results)
    if observer_only:
        return
    if testing:
        probe(study, dyn)
        return
    with (study.out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for stage in stages:
            episodes = park.choices.old.all_episodes(study.dates[stage], 5)
            for world in WORLDS:
                folder = study.out / stage / world
                folder.mkdir(parents=True, exist_ok=True)
                for method in ARMS:
                    path = folder / f"{method}.npz"
                    if not path.is_file():
                        trace = simulate(study, study.envs[world], episodes, dyn, method)
                        publish(path, **trace, observer_sha=OBSERVER_SHA)
                        print(seed, stage, world, method, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("seed", type=int, choices=range(10, 15))
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--verify-observer", action="store_true")
    parser.add_argument("--stages", choices=STAGES, nargs="+", default=STAGES)
    args = parser.parse_args()
    run(args.results, args.seed, args.probe, args.verify_observer, args.stages)
