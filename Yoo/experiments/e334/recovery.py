"""Limit the post-pulse actor to the estimated unmodified actor while monitoring water costs."""
import argparse
from copy import copy
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e333"))
from commands import HistoricalStudy, WORLDS, continue_env, floors, old, publish, recovery_brake, request
from bounded import Selector, STEPS, load_plans, save_complete
from feedback import AIR_MAX, WaterBudget, forecast, observer, update_reference
from overnight import compare
import pandas as pd

PROJECT = "e334_recovery_cap"
ARMS = ("estimated", "always", "known")
KEYS = ("air", "nh4", "max_do")


@torch.no_grad()
def simulate(study, world, dates, plans, levels, dyn, arm, known=None):
    assert (known is not None) == (arm == "known")
    env = study.envs[world]
    obs = env.reset(old.all_episodes(dates, 5))
    guard, nominal_guard = (recovery_brake(study.forecast) for _ in range(2))
    shadow = recovery_brake(study.forecast)
    decision = Selector(plans)
    budget = WaterBudget(len(obs), "cumulative")
    estimate = obs[:, :5].copy()
    last_air, last_zone = env.prev_air.copy(), env.prev_zone.copy()
    codes = np.zeros(len(obs), int)
    rows = []
    for t in range(120):
        if t == 95:
            env = continue_env(env, study.days)
        obs = env.obs()
        if t in STEPS:
            sensors = obs[:, [5, 9]]
            np.testing.assert_array_equal(sensors, np.repeat(sensors[::5], 5, axis=0))
            order = np.repeat(decision(t//6, sensors[::5]), 5)
            assert not codes[order>0].any()
            codes[order>0] = order[order>0]
        ended = (codes>0) & (t>=6*((codes-1)//3)+12)
        actor = study.agent.act_det(obs)[:, 0]
        uncapped = request(actor, codes, t, "conditional", env.state, levels)
        np.testing.assert_array_equal(uncapped[ended], actor[ended])
        if known is None:
            nominal_obs = obs.copy()
            nominal_obs[:, :5], nominal_obs[:, -1] = estimate, last_air/AIR_MAX
            nominal_env = copy(env)
            nominal_env.state, nominal_env.prev_air, nominal_env.prev_zone = estimate, last_air, last_zone
            nominal_actor = study.agent.act_det(nominal_obs)[:, 0]
            nominal_cmd, _ = nominal_guard(nominal_obs, nominal_actor, nominal_env)
            nominal_air = old.action_to_air(nominal_cmd)
        else:
            nominal_actor = old.air_to_action(known["actor"][:, t]).astype(actor.dtype)
            np.testing.assert_array_equal(old.action_to_air(nominal_actor), known["actor"][:, t])
        eligible = ended & ((arm=="always") | budget.allow())
        cap = eligible & (actor>nominal_actor)
        proposal = np.where(cap, nominal_actor, uncapped)
        command, _ = guard(obs, proposal, env)
        air = old.action_to_air(command)
        if cap.any():
            unmodified, _ = shadow(obs, uncapped, env)
            supplied_without_cap = old.action_to_air(unmodified)
        else:
            supplied_without_cap = air
        np.testing.assert_array_equal(air[~cap], supplied_without_cap[~cap])
        if known is None:
            frac, exo = env.x["frac"][:, t], env.x["exo"][:, t]
            next_zone = nominal_air[:, None]*frac
            shared = ((estimate == obs[:, :5]).all(axis=1) & (last_zone == env.prev_zone).all(axis=1)
                      & (air == nominal_air))
            factual_zone = air[:, None]*frac
            # Identical inputs have identical predictions even if other batch rows differ.
            diff = ~shared
            if diff.any():
                inp = [np.concatenate((a[diff], b[diff])) for a, b in
                       ((obs[:, :5], estimate), (exo, exo), (factual_zone, next_zone),
                        (env.prev_zone, last_zone))]
                factual_pred, nominal_pred = np.split(forecast(dyn, *inp), 2)
        obs, _, _, _, info = env.step(command)
        np.testing.assert_array_equal(air, info["air"])
        if known is None:
            estimate = obs[:, :5].copy()
            if diff.any():
                estimate[diff] = update_reference(estimate[diff], nominal_pred, factual_pred, dyn.hi)
            last_zone, last_air = next_zone, nominal_air
            ref_nh, ref_do = estimate[:, 0], estimate[:, 2:].max(axis=1)
        else:
            ref_nh = known["nh4"][:, t].astype(np.float32)
            ref_do = known["max_do"][:, t].astype(np.float32)
        actual_nh, actual_do = obs[:, 0], obs[:, 2:5].max(axis=1)
        budget.observe_difference(np.column_stack(((actual_nh>4).astype(float)-(ref_nh>4),
                                                  (actual_do>2).astype(float)-(ref_do>2), actual_nh-ref_nh)))
        rows.append(np.column_stack((air, env.state[:, 0], env.state[:, 2:].max(axis=1),
                                     old.action_to_air(actor), old.action_to_air(nominal_actor),
                                     old.action_to_air(proposal), eligible, cap, supplied_without_cap,
                                     ref_nh, ref_do)))
    keys = (*KEYS, "actor", "ref_actor", "request", "eligible", "cap", "same_state_uncapped", "ref_nh", "ref_do")
    return dict(day=np.repeat(dates, 5), member=env.member.copy(), code=codes,
                **dict(zip(keys, np.stack(rows, axis=1).transpose(2, 0, 1), strict=True)))


def verify(trace, before, base, known, arm):
    for key in ("day", "member", "code"):
        np.testing.assert_array_equal(trace[key], before[key])
    for key in (*KEYS, "actor", "ref_actor", "request", "ref_nh", "ref_do"):
        assert trace[key].shape == (len(trace["code"]), 120) and np.isfinite(trace[key]).all()
    end = np.where(trace["code"]>0, 6*((trace["code"]-1)//3)+12, 120)
    ended = np.arange(120) >= end[:, None]
    for key in KEYS:
        np.testing.assert_array_equal(trace[key][~ended], before[key][~ended])
        np.testing.assert_array_equal(trace[key][end==120], base[key][end==120])
    costs = np.stack(((trace["nh4"].astype(np.float32)>4).astype(float)-(trace["ref_nh"]>4),
                      (trace["max_do"].astype(np.float32)>2).astype(float)-(trace["ref_do"]>2),
                      trace["nh4"].astype(np.float32)-trace["ref_nh"].astype(np.float32)), axis=2)
    # The request at t can depend on the first t post-step observations only.
    prior = np.pad(costs.cumsum(axis=1)[:, :-1], ((0,0),(1,0),(0,0)))
    eligible = ended if arm=="always" else ended & (prior[:, :, :2]<=0).all(axis=2) & (prior[:,:,2]<=.05*np.arange(120))
    np.testing.assert_array_equal(trace["eligible"], eligible)
    cap = eligible & (trace["actor"]>trace["ref_actor"])
    np.testing.assert_array_equal(trace["cap"], cap)
    np.testing.assert_array_equal(trace["request"][cap], trace["ref_actor"][cap])
    np.testing.assert_array_equal(trace["request"][ended & ~cap], trace["actor"][ended & ~cap])
    np.testing.assert_array_equal(trace["same_state_uncapped"][~cap], trace["air"][~cap])
    if arm == "known":
        np.testing.assert_array_equal(trace["ref_actor"], known["actor"])


def run(root, seed):
    study = HistoricalStudy(seed, root / PROJECT)
    dyn = observer(root)
    for stage in ("fit", "check"):
        dates = study.dates[stage]
        plans = load_plans(root, seed, stage, dates)
        levels, _, _ = floors(study, stage, dates)
        rows = []
        for world in WORLDS:
            cell = Path(f"s{seed}") / stage / world
            folder = root / PROJECT / cell
            folder.mkdir(parents=True, exist_ok=True)
            with np.load(root/"e325_overnight"/cell/"neutral.npz") as f:
                base = dict(f)
            with np.load(root/"e332_bounded_cuts"/cell/"conditional.npz") as f:
                before = dict(f)
            with np.load(root/"e333_command_balance"/cell/"neutral.npz") as f:
                for key in ("day","member"):
                    np.testing.assert_array_equal(f[key],base[key])
                known = dict(actor=f["commands"][:,:,0], nh4=base["nh4"], max_do=base["max_do"])
            for arm in ARMS:
                path = folder/(arm+".npz")
                if not path.exists():
                    data = simulate(study, world, dates, plans, levels, dyn, arm, known if arm=="known" else None)
                    verify(data, before, base, known, arm)
                    publish(path, **data)
                with np.load(path) as f:
                    trace = dict(f)
                verify(trace, before, base, known, arm)
                for row in compare(trace, base):
                    rows.append(dict(seed=seed, stage=stage, world=world, arm=arm, **row))
                print(seed, stage, world, arm, int(trace["cap"].sum()), flush=True)
        save_complete(pd.DataFrame(rows), study.out/stage/"scores.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", required=True, type=int, choices=range(10, 15))
    args = p.parse_args()
    out = args.root/PROJECT/f"s{args.seed}"
    out.mkdir(exist_ok=True, parents=True)
    with (out/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.root, args.seed)
