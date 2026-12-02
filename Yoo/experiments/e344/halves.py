"""Replay the second half of the archived e324 intervention without the first half."""
import argparse
import fcntl
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e330"))
from midpoint import (HistoricalStudy, KEYS, STAGES, WORLDS, calendar_windows, coast,
                      factor, park, physical_step, publish, recovery_brake)

PROJECT = "e344_pulse_halves"


def late_scales(codes):
    age = np.arange(95) - (6 * ((codes - 1) // 3))[:, None]
    original = np.stack([factor(codes, t) for t in range(95)], axis=1)
    return np.where((codes[:, None] > 0) & (age >= 6) & (age < 12), original, 1000)


def check_scales():
    codes = np.arange(43)
    plan = late_scales(codes)
    for i, code in enumerate(codes):
        expected = np.full(95, 1000)
        if code:
            mid = 6 * ((code - 1) // 3) + 6
            expected[mid:mid + 6] = factor(codes[i:i+1], mid).item()
        np.testing.assert_array_equal(plan[i], expected)


@torch.no_grad()
def replay(study, world, dates, plan):
    env = study.envs[world]
    env.reset(park.choices.old.all_episodes(dates, 5))
    guard = recovery_brake(study.forecast)
    physical = np.stack([physical_step(study, env, guard, scale) for scale in plan.T], axis=1)
    return np.concatenate((physical, coast(study, env, guard)), axis=1)


def run(root, seed, stages):
    check_scales()
    study = HistoricalStudy(seed, root / PROJECT)
    calendar_windows(study, stages)
    with (study.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for stage in stages:
            dates = study.dates[stage]
            for world in WORLDS:
                cell = Path(f"s{seed}") / stage / world
                old = root / "e325_overnight" / cell
                dest = study.out / stage / (world + ".npz")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with np.load(old / "interleaved.npz") as full, np.load(old / "neutral.npz") as neutral:
                    codes = full["code"]
                    day, member = full["day"], full["member"]
                    np.testing.assert_array_equal(day, np.repeat(dates, 5))
                    np.testing.assert_array_equal(member, np.tile(np.arange(5), len(dates)))
                    for key in ("day","member"):
                        np.testing.assert_array_equal(full[key], neutral[key])
                    base = np.stack([neutral[k] for k in KEYS], axis=-1)
                    plan = late_scales(codes)
                    expected = full["scale"][:, :95].copy()
                    for i, code in enumerate(codes):
                        cutoff = 6 * ((code - 1) // 3) + 6 if code else 95
                        expected[i, :cutoff] = 1000
                    np.testing.assert_array_equal(plan, expected)
                if dest.exists():
                    with np.load(dest) as f:
                        for k, v in (("day", day), ("member", member), ("code", codes), ("scale", plan)):
                            np.testing.assert_array_equal(f[k], v)
                        late = f["late"]
                else:
                    late = replay(study, world, dates, plan)
                assert late.shape == base.shape == (60, 120, 3) and np.isfinite(late).all()
                for i, code in enumerate(codes):
                    cutoff = 6 * ((code - 1) // 3) + 6 if code else 120
                    np.testing.assert_array_equal(late[i, :cutoff], base[i, :cutoff])
                if not dest.exists():
                    publish(dest, day=day, member=member, code=codes, scale=plan, late=late)
                print(seed, stage, world, "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=range(10, 15))
    p.add_argument("stage", nargs="*", choices=STAGES)
    args = p.parse_args()
    run(args.root, args.seed, args.stage or STAGES)
