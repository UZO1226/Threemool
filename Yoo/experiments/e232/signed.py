"""Compare terminal signed NH4 cost with the e230 narrow binary-cost control."""
from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
import sys

import joblib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e229"))
import residual as base

OUT = base.ROOT / "e232"
CONTROL = base.ROOT / "e230"
base.CONFIG = replace(base.CONFIG, total_steps=26880, init_log_std=math.log(.05), cost_limit=.05)
base.OUT = OUT


def signed(trace, neutral):
    return (trace[:, :, 1] - neutral[:, :, 1]).mean(axis=1)


def inputs():
    train, _, env, floor = base.world("raw")
    eps = [(day, member) for day in train for member in range(4)]
    model = joblib.load(base.ROOT / "e225/feedback.joblib")
    return eps, env, floor, model


def prepare():
    OUT.mkdir(exist_ok=True)
    for name in ("neutral.npz", "normalizer.json"):
        shutil.copyfile(base.ROOT / "e229" / name, OUT / name)
    with np.load(OUT / "neutral.npz") as data:
        neutral = data["trace"]
    first = []
    for seed in range(4):
        with np.load(CONTROL / f"paired{seed}.npz") as data:
            first.append(signed(data["narrow_initial_trace"], neutral[data["initial_indices"]]).mean())
    full = []
    if np.mean(first) > .025:
        eps, env, floor, model = inputs()
        for seed in range(4):
            agent = base.make_agent("ppo", seed)
            torch.manual_seed(1000 + seed)
            env.reset(eps)
            _, trace, _ = base.roll(agent, env, model, floor, True, neutral)
            full.append(signed(trace, neutral).mean())
    report = dict(initial=first, full=full, passed=bool(np.mean(full or first) <= .025))
    (OUT / "preflight.json").write_text(json.dumps(report))
    print(report, flush=True)


def noise_for(draw, days):
    if draw == -1:
        return None
    noise = np.random.default_rng(23100 + draw).standard_normal((days, 7)) * .001
    return np.repeat(noise, 4, axis=0)


def assess(seed):
    eps, env, floor, model = inputs()
    folder = OUT / "eval"
    folder.mkdir(exist_ok=True)
    for arm, origin in (("binary", CONTROL / "narrow"), ("signed", OUT)):
        agent = base.make_agent("ppo", seed)
        agent.load(origin / f"ppo/seed{seed}/last")
        for draw in range(-1, 8):
            dest = folder / f"{arm}{seed}_{draw}.npz"
            if dest.exists():
                continue
            env.reset(eps)
            noise = noise_for(draw, len(eps) // 4)
            _, trace, actions = base.roll(agent, env, model, floor, False, multiplier_noise=noise)
            if arm == "binary" and draw == -1:
                with np.load(CONTROL / f"paired{seed}.npz") as old:
                    np.testing.assert_allclose(trace, old["narrow"], rtol=0, atol=1e-8)
            tmp = dest.with_suffix(".part.npz")
            np.savez_compressed(tmp, trace=trace, actions=actions)
            tmp.replace(dest)
        print(arm, seed, "nine evaluations complete", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare()
    elif cmd == "train":
        assert json.loads((OUT / "preflight.json").read_text())["passed"]
        base.train_agent("ppo", int(sys.argv[2]), terminal_cost=signed)
    elif cmd == "assess":
        assess(int(sys.argv[2]))
