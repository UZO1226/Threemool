"""Paired factorial closed-loop simulations and equal-air open-loop replays."""
from pathlib import Path
import argparse
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e239"))
import compensation as cp

base = cp.base
DRAWS = [-1, *range(24401, 24409)]
OUT = base.ROOT / "e244"


def block_noise(draw, count):
    if draw < 0:
        return np.zeros((count, 7))
    return np.random.default_rng(draw).normal(0, .001, (count, 7))


def simulate(env, episodes, feedback, floor, gate, phase, noise, commands=None):
    env.reset(episodes)
    history = []
    chosen = []
    for t in range(95):
        if commands is not None:
            flow = commands[:, t]
        else:
            if t < 84:
                if t % 12 == 0:
                    low = gate & (env.state[:, 0] <= .3)
                sign = 1 if t % 12 < 6 else -1
                scale = np.where(low, .9, 1 + phase * sign / 10) + noise[:, t // 12]
            else:
                scale = 1.
            flow = cp.it.limited(feedback, env.state, env.x["exo"][:, t], scale, floor)
        chosen.append(flow)
        _, _, _, done, info = env.step(base.f.park.air_to_action(flow))
        history.append(np.c_[info["air"], env.state[:, 0], env.state[:, 2:].max(1)])
    assert done
    return np.stack(history, 1), np.stack(chosen, 1)


def evaluate(world, gate, phase, out):
    train, dev, env, floor = base.world(world)
    feedback = joblib.load(base.ROOT / "e225/feedback.joblib")
    for split, days in (("train", train), ("dev", dev)):
        episodes = [(day, member) for day in days for member in range(5)]
        dest = out / f"{world}_{split}_{gate}_{phase}.npz"
        if dest.exists():
            continue
        details = {}
        metrics = []
        for start in range(0, len(DRAWS), 3):
            draws = DRAWS[start:start + 3]
            noise = np.concatenate([block_noise(k, len(days)).repeat(5, axis=0) for k in draws])
            h, flows = simulate(env, episodes * len(draws), feedback, floor, gate, phase, noise)
            metrics.append(base.metrics(h).reshape(len(draws), len(episodes), 4))
            if start == 0:
                n = len(episodes)
                details["trace"] = h[:n].copy()
                if gate:
                    cmds = flows[:n].copy()
                    original, _ = simulate(env, episodes, feedback, floor, gate, phase, None, cmds)
                    np.testing.assert_array_equal(original, h[:n])
                    uniform = cmds.copy()
                    blocks = uniform[:, :84].reshape(n, 7, 12)
                    blocks[:] = h[:n, :84, 0].reshape(n, 7, 12).mean(2, keepdims=True)
                    flat, _ = simulate(env, episodes, feedback, floor, gate, phase, None, uniform)
                    actual = h[:n, :84, 0].reshape(n, 7, 12).mean(2)
                    replay = flat[:, :84, 0].reshape(n, 7, 12).mean(2)
                    np.testing.assert_allclose(replay, actual, rtol=0, atol=.002)
                    np.testing.assert_array_equal(h[:n, 84:, 0], flat[:, 84:, 0])
                    details["flat"] = flat
        temp = dest.with_suffix(".part.npz")
        np.savez_compressed(temp, day=[d for d, _ in episodes], member=[m for _, m in episodes],
                            draw=DRAWS, metrics=np.concatenate(metrics), **details)
        temp.replace(dest)
        print(dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("world", choices=("raw", "refit"))
    parser.add_argument("gate", type=int, choices=(0, 1))
    parser.add_argument("phase", type=int, choices=(-1, 0, 1))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    evaluate(args.world, args.gate, args.phase, args.out)
