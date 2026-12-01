"""Repeat the e211 control family with a one-step trend from on-policy NH4 observations."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e211"))
from replay import choices, command


def forecast(current, previous):
    return np.maximum(0., 2 * current - previous)


def run(root, prefix, seed, world):
    choices.torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    env, _, episodes, policy, _, _ = choices.load(prefix, seed)
    if world == "refit":
        env.dyn = choices.trial.fast.FastDynamics(root / f"e198/prefix{prefix}/surrogate.pkl")
    cell = Path(world) / f"p{prefix}_s{seed}"
    dest = root / "e212" / cell
    dest.mkdir(parents=True, exist_ok=True)
    with np.load(root / "e211" / cell / "rule_35_125_1.npz") as archive:
        first_air = archive["air"][:, 0]
    for threshold, magnitude, bidirectional in product((3., 3.5, 4.), (.125, .25), (False, True)):
        path = dest / f"trend_{int(threshold * 10)}_{int(magnitude * 1000)}_{int(bidirectional)}.npz"
        if path.exists():
            continue
        obs = env.reset(episodes)
        previous = obs[:, 0].copy()
        trace = {k: [] for k in ("before", "actor", "action", "air", "nh4", "max_do")}
        for step in range(95):
            current = obs[:, 0].copy()
            score = forecast(current, previous)
            if step == 0:
                np.testing.assert_array_equal(score, current)
            actor = policy.agent.act_det(obs)[:, 0]
            action = command(actor, score, threshold, magnitude, bidirectional)
            obs, _, _, done, info = env.step(action)
            if step == 0 and (threshold, magnitude, bidirectional) == (3.5, .125, True):
                np.testing.assert_array_equal(first_air, info["air"])
            for name, data in zip(trace, (current, actor, action, info["air"], env.state[:, 0], env.state[:, 2:].max(1))):
                trace[name].append(data.copy())
            previous = current
        assert done
        tmp = path.with_suffix(".part.npz")
        np.savez_compressed(tmp, **{k: np.stack(v, axis=1) for k, v in trace.items()},
                            day=np.array([d for d, _ in episodes]), member=env.member)
        tmp.replace(path)
    print(prefix, seed, world, "12 trend trajectories complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prefix", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("world", choices=("raw", "refit"))
    args = parser.parse_args()
    np.testing.assert_array_equal(forecast(np.array([2., 3., 0.]), np.array([1., 4., 2.])), [3., 2., 0.])
    run(args.root, args.prefix, args.seed, args.world)
