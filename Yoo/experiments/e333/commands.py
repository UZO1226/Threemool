"""Replay frozen aeration policies and record the three physical airflow commands."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e332"))
from bounded import BINS, HistoricalStudy, WORLDS, factor, floors, limit, park, publish, recovery_brake
from overnight import continue_env

PROJECT = "e333_command_balance"
ARMS = ("neutral", "original", "conditional")
old = park.choices.old


def schedule(actor, scales):
    proposal = actor.copy()
    for multiplier in np.unique(scales[scales != 1000]):
        rows = scales == multiplier
        proposal[rows] = old.scale(actor[rows], int(multiplier))
    return proposal


def request(actor, codes, t, arm, state, levels):
    if t >= 95 or arm == "neutral":
        return actor
    scale = factor(codes, t)
    proposed = schedule(actor, scale)
    if arm == "conditional":
        bands = np.searchsorted(BINS, state[:, 0].astype(np.float32))
        lower = levels[np.arange(len(codes)), bands]
        proposed, _ = limit(actor, proposed, scale, lower)
    return proposed


@torch.no_grad()
def record(study, dates, world, arm, levels, reference):
    env = study.envs[world]
    env.reset(old.all_episodes(dates, 5))
    np.testing.assert_array_equal(np.repeat(dates, 5), reference["day"])
    np.testing.assert_array_equal(env.member, reference["member"])
    codes = reference["code"]
    guard = recovery_brake(study.forecast)
    rows = []
    for t in range(120):
        if t == 95:
            env = continue_env(env, study.days)
        obs = env.obs()
        actor = study.agent.act_det(obs)[:, 0]
        proposed = request(actor, codes, t, arm, env.state, levels)
        action, _ = guard(obs, proposed, env)
        _, _, _, _, info = env.step(action)
        delivered = info["air"]
        for values, key in ((delivered, "air"), (env.state[:, 0], "nh4"),
                            (env.state[:, 2:].max(axis=1), "max_do")):
            np.testing.assert_array_equal(values, reference[key][:, t])
        np.testing.assert_array_equal(delivered, old.action_to_air(action))
        rows.append(np.column_stack((old.action_to_air(actor), old.action_to_air(proposed), delivered)))
    return dict(commands=np.stack(rows, axis=1), day=reference["day"], member=env.member, code=codes)


def run(root, seed):
    study = HistoricalStudy(seed, root / PROJECT)
    for stage in ("fit", "check"):
        dates = study.dates[stage]
        levels, _, _ = floors(study, stage, dates)
        for world in WORLDS:
            cell = Path(f"s{seed}") / stage / world
            folder = root / PROJECT / cell
            folder.mkdir(parents=True, exist_ok=True)
            for arm in ARMS:
                archive = root / "e325_overnight" / cell / ("interleaved.npz" if arm == "original" else "neutral.npz")
                if arm == "conditional":
                    archive = root / "e332_bounded_cuts" / cell / "conditional.npz"
                dest = folder / (arm + ".npz")
                with np.load(archive) as f:
                    if not dest.exists():
                        publish(dest, **record(study, dates, world, arm, levels, f))
                    with np.load(dest) as saved:
                        for key in ("day", "member", "code"):
                            np.testing.assert_array_equal(saved[key], f[key])
                        commands = saved["commands"]
                        assert commands.shape == (len(dates)*5, 120, 3) and np.isfinite(commands).all()
                        np.testing.assert_array_equal(commands[:, :, 2], f["air"])
                print(seed, stage, world, arm, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=range(10, 15))
    args = parser.parse_args()
    out = args.root / PROJECT / f"s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.root, args.seed)
