"""Run fixed physical attenuation with either applied or unattenuated shielded flow memory."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "e275"))
from shadow import PairedBrake
from score_samples import HistoricalStudy, ROOT, WORLDS, park, publish
from darrow_env import AIR_MAX, BatchEnv, Dynamics

STAGES = ("fit", "check", "early", "late")
ARMS = ("baseline", "executed", "nominal")
TRACE = ("air", "nh4", "max_do", "proposed_air", "nominal_air", "actor_previous")


def actor_observation(measured, previous):
    observed = measured.copy()
    observed[:, -1] = previous / AIR_MAX
    return observed


@torch.no_grad()
def trajectory(study, env, episodes, arm, scale, independent=False):
    measured = env.reset(episodes)
    previous = env.prev_air.copy()
    paired = PairedBrake(study.forecast)
    if independent:
        nominal_guard = park.brake(study.forecast)
        applied_guard = park.brake(study.forecast)
    data = {k: [] for k in TRACE}
    for _ in range(env.T):
        observed = actor_observation(measured, previous) if arm == "nominal" else measured
        actor = study.agent.act_det(observed)[:, 0]
        reduced = park.choices.old.scale(actor, scale)
        if independent:
            nominal_cmd, _ = nominal_guard(measured, actor, env)
            applied_cmd, _ = applied_guard(measured, reduced, env)
        else:
            nominal_cmd, applied_cmd = paired(measured, env, actor, reduced)
        nominal_air = park.action_to_air(nominal_cmd)
        measured, _, _, _, info = env.step(applied_cmd)
        previous = nominal_air
        values = (info["air"], env.state[:, 0], env.state[:, 2:].max(1),
                  park.action_to_air(reduced), nominal_air, observed[:, -1])
        for key, value in zip(TRACE, values):
            data[key].append(value.copy())
    arrays = {k: np.stack(v, axis=1) for k, v in data.items()}
    assert all(np.isfinite(v).all() for v in arrays.values())
    return dict(day=np.array([d for d, _ in episodes]), member=env.member.copy(), **arrays)


def verify_existing(trace, seed, stage, world, scale):
    if stage == "early":
        source = ROOT / f"e201/{world}/p108_s{seed}/shield_actor_{scale}.npz"
    else:
        source = ROOT / f"e260_cross/c108_p108/{world}/s{seed}_{scale}.npz"
    with np.load(source) as ref:
        for key in ("day", "member", *TRACE[:4]):
            np.testing.assert_array_equal(trace[key], ref[key])


def run(out, seed, probe):
    study = HistoricalStudy(seed, out)
    folder = study.out
    if probe:
        episodes = park.choices.old.all_episodes(study.dates["fit"][:1], 5)
        for world in WORLDS:
            model = (study.prep / "surrogate.pkl" if world == "raw"
                     else ROOT / "e198/prefix108/surrogate.pkl")
            fast = study.envs[world]
            reference = BatchEnv(study.days, Dynamics(model))
            for arm, scale in (("baseline", 1000), ("nominal", 1000), ("nominal", 900)):
                real = trajectory(study, fast, episodes, arm, scale)
                ref = trajectory(study, reference, episodes, arm, scale, independent=True)
                for key in real:
                    np.testing.assert_array_equal(real[key], ref[key])
                if arm == "baseline":
                    base = real
                elif scale == 1000:
                    for key in base:
                        np.testing.assert_array_equal(base[key], real[key])
            print(seed, world, "unit scale and independent controllers verified", flush=True)
        return
    with (folder / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for stage in STAGES:
            episodes = park.choices.old.all_episodes(study.dates[stage], 5)
            for world in WORLDS:
                dest = folder / stage / world
                dest.mkdir(parents=True, exist_ok=True)
                for arm in ARMS:
                    path = dest / f"{arm}.npz"
                    if path.exists():
                        continue
                    scale = 1000 if arm == "baseline" else 900
                    trace = trajectory(study, study.envs[world], episodes, arm, scale)
                    if stage in ("early", "late") and arm != "nominal":
                        verify_existing(trace, seed, stage, world, scale)
                    publish(path, **trace)
                    print(seed, stage, world, arm, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int, choices=range(10, 15))
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    run(args.out, args.seed, args.probe)
