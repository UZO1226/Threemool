"""Predict guarded air cost until release and day end, then deploy the day forecast."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e368"))
import project
sys.path.insert(0, str(HERE.parent / "e382"))
import weighted

pi = project.pi
value = weighted.value
PROJECT = "e388_day_forecast"
METHODS = ("history", "six", "day")


@torch.no_grad()
def forecast(agent, dyn, guard, obs, exo, frac, prev_zone, first, steps, *, exo_path=None, frac_path=None,
             fixed_members=False):
    """Return the four arms' total projected volume up to six steps and until today ends."""
    n, members = len(obs), dyn.n_members
    assert steps > 0 and first.shape == (n, 4)
    particles = members**2 if fixed_members else members
    copies = 4 * particles
    arm = np.tile(np.repeat(np.arange(4), particles), n)
    guard_id = np.tile(np.arange(members), n * copies // members)
    if fixed_members:
        plant_id = np.tile(np.repeat(np.arange(members), members), n * 4)
    state = np.repeat(obs, copies, axis=0)
    covariates = np.repeat(exo, copies, axis=0)
    angle = np.arctan2(covariates[:, 2], covariates[:, 3])
    fraction = np.repeat(frac, copies, axis=0)
    last_zone = np.repeat(prev_zone, copies, axis=0)
    flow = np.repeat(first.ravel(), particles)
    volume = np.zeros_like(flow, dtype=float)
    context = SimpleNamespace(t=0, member=guard_id,
                              x={"exo": covariates[:, None, :], "frac": fraction[:, None, :]})
    if exo_path is not None:
        np.testing.assert_array_equal(exo_path[:, 0], exo)
        assert exo_path.shape == (n, steps, exo.shape[-1])
    if frac_path is not None:
        np.testing.assert_array_equal(frac_path[:, 0], frac)
        assert frac_path.shape == (n, steps, frac.shape[-1])
    for h in range(steps):
        nh = state[:, 0].astype(float)
        if h:
            if exo_path is not None:
                covariates[:] = np.repeat(exo_path[:, h], copies, axis=0)
                state[:, 5] = covariates[:, 0] / 1000.
                state[:, 6] = covariates[:, 1] / 10.
                state[:, 9] = covariates[:, 4] / 50.
            if frac_path is not None:
                fraction[:] = np.repeat(frac_path[:, h], copies, axis=0)
            clock = angle + 2 * np.pi * h / 96
            covariates[:, 2] = np.sin(clock)
            covariates[:, 3] = np.cos(clock)
            state[:, 7:9] = covariates[:, 2:4]
            context.state = state[:, :5].astype(float)
            context.prev_zone = last_zone
            context.prev_air = flow
            actor = agent.act_det(state)[:, 0]
            command, _ = guard(state, actor, context)
            base = pi.old.action_to_air(command)
            if h < 6:
                wish = pi.limits(base, pi.pi_target(flow, nh, last_nh), "both")
                allowed = (((arm & 1) > 0) & (wish < base)) | (((arm & 2) > 0) & (wish > base))
                proposal = actor.copy()
                proposal[allowed] = pi.request_for(wish[allowed], base[allowed], actor.dtype)
                alternative, _ = guard(state, proposal, context)
                candidate = pi.old.action_to_air(alternative)
                take = allowed & pi.inside(candidate - base, wish - base)
                flow = np.where(take, candidate, base)
            else:
                flow = base
        volume += .25 * flow
        if h + 1 == min(6, steps):
            trial = volume.copy()
        if h + 1 < steps:
            zone = fraction * flow[:, None]
            if fixed_members:
                water = dyn.step(state[:, :5].astype(float), covariates, zone, last_zone, plant_id)
                if h == 0:
                    unique = np.arange(0, len(state), particles)
                    mean = project.quality.forecast(dyn, state[unique, :5], covariates[unique],
                                                    zone[unique], last_zone[unique])
                    np.testing.assert_allclose(water.reshape(-1,particles,5).mean(1), mean,
                                               atol=1e-8, rtol=0)
            else:
                water = project.quality.forecast(dyn, state[:, :5], covariates, zone, last_zone)
            state[:, :5] = water
            state[:, -1] = flow / pi.AIR_MAX
            last_nh, last_zone = nh, zone
    out = np.stack([trial, volume], axis=-1).reshape(n, 4, particles, 2).mean(axis=2)
    assert np.isfinite(out).all()
    return out


def observed_query(t, rows, obs, log):
    now = np.column_stack((obs[rows, 0], obs[rows, 2:5].max(axis=1))).astype(float)
    past = log[t - 7][rows, 1:].astype(np.float32).astype(float)
    volume = np.stack([step[rows, 0] for step in log[t - 6:t]], axis=1).sum(1) * .25
    return np.column_stack((now, now - past, volume, np.full(len(rows), t)))


def run(root, seed, *, project_name=PROJECT, fixed_members=False):
    study = pi.HistoricalStudy(seed, root / project_name)
    dyn = project.quality.observer(root)
    guard = pi.recovery_brake(study.forecast)
    with np.load(root / "e324_interleaved_starts" / f"s{seed}" / "rules_check.npz") as rules:
        dates = rules["training_days"][:-1]
    x, y, scale, use = value.training(root, seed, dates)
    gain, admissible, denom = weighted.training_scores(root, seed, dates)
    weights, _, _ = weighted.prices(gain, admissible)
    assert value.NAMES == ("off", "cut", "raise", "both")
    for world in value.WORLDS:
        dest = study.out / (world + ".npz")
        if dest.exists():
            continue
        day, member, codes, actual = value.directions.load(root, seed, "check", world)
        env = study.envs[world]
        starts = np.where(codes, 6 * ((codes - 1) // 3) + 12, 120)
        n = len(day)
        picks = np.zeros((n, len(METHODS)), int)
        forecasts = np.zeros((n, 4, 2))
        first_flow = np.zeros((n, 4))
        visits = np.zeros(n, int)

        def switch(t, obs, log, base, goal, candidate, available):
            rows = np.flatnonzero(starts == t)
            if len(rows):
                assert env.t == t < 95
                change = np.where(available[rows], candidate[rows] - base[rows], 0.)
                first = base[rows, None] + np.column_stack((np.zeros(len(rows)), np.minimum(change, 0.),
                                                           np.maximum(change, 0.), change))
                first_flow[rows] = first
                forecasts[rows] = forecast(study.agent, dyn, guard, obs[rows], env.x["exo"][rows, t],
                                           env.x["frac"][rows, t], env.prev_zone[rows], first, 95 - t,
                                           fixed_members=fixed_members)
                query = observed_query(t, rows, obs, log)[:, use] / scale[use]
                for j, i in enumerate(rows):
                    historical = np.stack([value.estimate(s, c, query[j], True) for s, c in zip(x, y)])
                    day_est = historical[:, :, 0, 0] - historical[:, :1, 0, 0]
                    picks[i, 0] = weighted.choose(historical, denom, weights)["learned"]
                    for mode in (1, 2):
                        delta = forecasts[i, :, mode - 1] - forecasts[i, 0, mode - 1]
                        table = historical.copy()
                        table[..., 0] += (delta - day_est)[..., None]
                        picks[i, mode] = weighted.choose(table, denom, weights)["learned"]
                visits[rows] += 1
            action = picks[:, 2]
            authorized = (((action & 1) > 0) & (candidate < base)) | (((action & 2) > 0) & (candidate > base))
            return (starts <= t) & (t < starts + 6) & authorized

        trace, _ = pi.simulate(study, world, study.dates["check"], codes, "both", initial_pulse=False,
                               recovery_switch=switch)
        np.testing.assert_array_equal(visits, (codes > 0).astype(int))
        rows = np.flatnonzero(codes)
        np.testing.assert_array_equal(first_flow[rows], np.column_stack([actual[name][rows, starts[rows], 0]
                                                                        for name in value.NAMES]))
        np.testing.assert_array_equal(trace, np.stack([actual[value.NAMES[a]][i] for i, a in enumerate(picks[:, 2])]))
        pi.publish(dest, day=day, member=member, code=codes, picks=picks, projections=forecasts, trace=trace)
        print(seed, world, "verified", int(visits.sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=range(10, 15))
    args = parser.parse_args()
    run(args.root, args.seed)
