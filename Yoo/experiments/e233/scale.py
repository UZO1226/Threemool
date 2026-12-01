"""Train paired 240-update policies and replay the same measurement protocol."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e232"))
from signed import base, inputs, noise_for, signed

OUT = base.ROOT / "e233"


def configure(scale):
    base.CONFIG = replace(base.CONFIG, total_steps=53760, cost_limit=.05 * scale)
    base.OUT = OUT / f"x{scale}"
    assert base.CONFIG.n_updates == 240


def prepare():
    for scale in (1, 5):
        configure(scale)
        base.OUT.mkdir(parents=True, exist_ok=True)
        for name in ("normalizer.json", "neutral.npz"):
            shutil.copyfile(base.ROOT / "e232" / name, base.OUT / name)
    with np.load(base.OUT / "neutral.npz") as z:
        ref = z["trace"]
        assert ref.shape == (432, 95, 3)
        example = ref.copy()
        example[:, :, 1] -= .02
        np.testing.assert_allclose(5 * signed(example, ref), -.1, atol=1e-10)


def train(seed, scale):
    configure(scale)
    base.train_agent("ppo", seed, terminal_cost=lambda h, ref: scale * signed(h, ref))


def evaluate(folder, seed, dest, repeats):
    eps, env, floor, model = inputs()
    agent = base.make_agent("ppo", seed)
    agent.load(folder / f"ppo/seed{seed}/last")
    dest.mkdir(parents=True, exist_ok=True)
    for draw in range(-1, repeats):
        path = dest / f"seed{seed}_{draw}.npz"
        if path.exists():
            continue
        env.reset(eps)
        _, trace, actions = base.roll(agent, env, model, floor, False,
                                      multiplier_noise=noise_for(draw, len(eps) // 4))
        tmp = path.with_suffix(".part.npz")
        np.savez_compressed(tmp, trace=trace, actions=actions)
        tmp.replace(path)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare()
    else:
        seed, scale = map(int, sys.argv[2:])
        configure(scale)
        if cmd == "train":
            train(seed, scale)
        elif cmd == "evaluate":
            evaluate(base.OUT, seed, base.OUT / "eval", 8)
        elif cmd == "review":
            folder = OUT / "review" / ("long" if scale == 1 else "scaled")
            evaluate(folder, seed, folder / "eval", 0)
        else:
            raise ValueError(cmd)
