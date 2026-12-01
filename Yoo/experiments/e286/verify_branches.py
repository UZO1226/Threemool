"""Recompute one interior set of training branches using the original Park implementation."""
import argparse
from pathlib import Path

import numpy as np
import torch

from profiles import HistoricalStudy, park
from darrow_env import AIR_MAX


@torch.no_grad()
def verify(root, seed):
    study = HistoricalStudy(seed, root / "e286_paired_profiles")
    episodes = park.choices.old.all_episodes(study.dates["fit"], 5)
    profiles = ((1., 1.), (.95, .95), (1.1, .8), (.8, 1.1))
    for world, env in study.envs.items():
        with np.load(study.out / f"training_{world}.npz") as data:
            selected = data["step"] == 12
            np.testing.assert_array_equal(data["day"][selected], [d for d, _ in episodes])
            np.testing.assert_array_equal(data["member"][selected], [m for _, m in episodes])
            costs = data["outcomes"][selected]
        for option, (first, second) in enumerate(profiles):
            observed = env.reset(episodes)
            guard = park.brake(study.forecast)
            total = np.zeros((len(episodes), 4))
            for t in range(36):
                actor = study.agent.act_det(observed)[:, 0]
                factor = first if 12 <= t < 18 else second if 18 <= t < 24 else 1.
                if factor != 1.:
                    volume_rate = np.clip(park.action_to_air(actor) * factor, 0., AIR_MAX)
                    actor = park.air_to_action(volume_rate).astype(actor.dtype)
                command, _ = guard(observed, actor, env)
                observed, _, _, _, info = env.step(command)
                if t >= 12:
                    ammonia = env.state[:, 0]
                    oxygen = env.state[:, 2:].max(axis=1)
                    total[:, 0] += info["air"] / 4
                    total[:, 1] += 15 * (ammonia > 4)
                    total[:, 2] += 15 * (oxygen > 2)
                    total[:, 3] += ammonia
            total[:, 3] /= 24
            np.testing.assert_allclose(total, costs[:, option], rtol=0, atol=1e-9)
        print(seed, world, len(episodes) * len(profiles), "branch outcomes matched", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=range(10, 15))
    args = parser.parse_args()
    verify(args.root, args.seed)
