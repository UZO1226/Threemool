"""Replay both interior policies under the crossed plant fit and DO mapping."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "e278"))
from search import HistoricalStudy, set_direction, publish
from score_samples import park
from darrow_env import Dynamics

STAGES = ("fit", "check", "early", "late")
MAPPINGS = ("legacy", "corrected")


def scales(seed, stage):
    return (0., 1., .5, .25) if seed == 10 and stage == "check" else (0., 1.)


def historical(results, seed, stage, world, size):
    pool = results / f"e278_whole_policy/s{seed}"
    prior = results / f"e280_interior/s{seed}/quadratic"
    name = "_".join(float(k).hex() for k in (size, 0, 0)) + ".npz"
    if stage == "fit":
        return (prior / "extra" if size else pool / "baseline") / stage / world / name
    if stage == "check" and (not size or seed == 10):
        if size:
            with np.load(prior / "direction.npz") as dr, np.load(prior / "extra/proposal.npz") as ext:
                np.testing.assert_array_equal(dr["coefficient"], ext["coefficient"])
        return prior / stage / world / name
    if not size and stage == "early":
        return results / f"e201/{world}/p108_s{seed}/shield_actor_1000.npz"
    if not size and stage == "late":
        return results / f"e260_cross/c108_p108/{world}/s{seed}_1000.npz"
    return None


def outcomes(air, nh4, oxygen):
    return np.column_stack([np.add.accumulate(.25*air, axis=1)[:, -1],
                            15*(nh4 > 4).sum(axis=1), 15*(oxygen > 2).sum(axis=1)])


def from_archive(path, size):
    with np.load(path) as a:
        result = {k: a[k] for k in ("day", "member", "nh4")}
        if "theta" in a:
            np.testing.assert_array_equal(a["theta"], [size, 0., 0.])
            result["outcomes"] = a["outcomes"]
        else:
            result["outcomes"] = outcomes(a["air"], a["nh4"], a["max_do"])
        np.testing.assert_array_equal(result["outcomes"][:, 1], 15*(result["nh4"] > 4).sum(axis=1))
    return result


@torch.no_grad()
def simulate(study, env, episodes):
    shield = park.brake(study.forecast)
    obs = env.reset(episodes)
    trace = np.empty((3, len(obs), env.T))
    for t in range(env.T):
        proposed = study.agent.act_det(obs)[:, 0]
        applied, _ = shield(obs, proposed, env)
        obs, _, _, _, info = env.step(applied)
        trace[:, :, t] = info["air"], env.state[:, 0], env.state[:, 2:].max(axis=1)
    air, nh4, oxygen = trace
    return dict(day=np.asarray([d for d, _ in episodes]), member=env.member.copy(),
                nh4=nh4, max_do=oxygen, air=air, outcomes=outcomes(air, nh4, oxygen))


def verify_corrected_dynamics(study, path, env):
    slow = Dynamics(path)
    sample = park.choices.old.all_episodes(study.dates["fit"][:1], 5)
    env.reset(sample)
    for t in (0, 47, 94):
        state = env.x["state"][:, t]
        exo = env.x["exo"][:, t]
        current = env.x["zone"][:, t]
        previous = env.x["zone"][:, max(0, t-1)]
        for factor in (.9, 1.):
            args = (state, exo, factor*current, previous, env.member)
            np.testing.assert_array_equal(env.dyn.step(*args), slow.step(*args))


def run(results, seed, world, stages):
    out = results / "e282_sensor_mapping"
    folder = out / f"s{seed}" / world
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        corrected = out / world / "corrected.pkl"
        metadata = json.loads((corrected.parent / "model.json").read_text())
        assert hashlib.sha256(corrected.read_bytes()).hexdigest() == metadata["corrected"]
        study = HistoricalStudy(seed, out)
        plant = park.choices.trial.fast
        fixed_env = plant.BatchEnv(study.days, plant.FastDynamics(corrected))
        verify_corrected_dynamics(study, corrected, fixed_env)
        proposed = results / f"e280_interior/s{seed}/quadratic/extra/proposal.npz"
        features = results / f"e272_actor_gradient/s{seed}/basis.npz"
        with np.load(proposed) as p, np.load(features) as f:
            assert int(p["duplicate"]) == -1
            coefficient = p["coefficient"]
            set_direction(study, study.head, coefficient, f["basis"], f["center"])
        for stage in stages:
            episodes = park.choices.old.all_episodes(study.dates[stage], 5)
            for mapping in MAPPINGS:
                env = fixed_env if mapping == "corrected" else study.envs[world]
                dest = folder / mapping / stage
                dest.mkdir(parents=True, exist_ok=True)
                for size in scales(seed, stage):
                    target = dest / f"{size:g}.npz"
                    if target.is_file():
                        continue
                    study.head.set([size, 0., 0.])
                    old = historical(results, seed, stage, world, size) if mapping == "legacy" else None
                    if old is None:
                        trace = simulate(study, env, episodes)
                    else:
                        trace = from_archive(old, size)
                        # Verify policy reconstruction and current code path on a full measured fit.
                        if stage == "fit" and size == 1.:
                            measured = simulate(study, env, episodes)
                            for key in trace:
                                np.testing.assert_array_equal(trace[key], measured[key])
                            trace = measured
                    assert list(zip(trace["day"], trace["member"])) == list(episodes)
                    publish(target, **trace, scale=size, coordinates=size*coefficient,
                            source=str(old or ""), mapping=mapping, world=world, seed=seed)
                    print(seed, world, mapping, stage, size, "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("seed", type=int, choices=(10, 13))
    p.add_argument("world", choices=("raw", "refit"))
    p.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    args = p.parse_args()
    run(args.results, args.seed, args.world, args.stages)
