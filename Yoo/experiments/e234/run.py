"""Train and evaluate representation arms with matched dates and block-level perturbations."""
from dataclasses import replace
from pathlib import Path
import shutil
import sys

import joblib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e232"))
from signed import base, signed

OUT = base.ROOT / "e234"
base.OUT = OUT
base.CONFIG = replace(base.CONFIG, total_steps=53760, cost_limit=.25)


def prepare():
    OUT.mkdir(exist_ok=True)
    for name in ("neutral.npz", "normalizer.json"):
        shutil.copyfile(base.ROOT / "e232" / name, OUT / name)
    for seed in range(8, 16):
        fixed, full = [base.make_agent(arm, seed) for arm in ("frozen", "full")]
        for name in ("pi", "fixed_encoder", "vr", "vc"):
            x, y = [getattr(a, name).state_dict() for a in (fixed, full)]
            assert all(torch.equal(x[k], y[k]) for k in x)
    cost = np.zeros((7, 4))
    cost[-1] = [-4., 0., .2, 1.7]
    end = np.zeros_like(cost)
    end[-1] = 1
    target = base.feasibility_targets(cost, np.zeros_like(cost), end, end, .9)
    np.testing.assert_allclose(target, .9 ** np.arange(6, -1, -1)[:, None] * cost[-1].clip(0))


def evaluate(arm, seed, pilot=False):
    folder = OUT / ("pilot" if pilot else "main_eval") / arm / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    agent = base.make_agent(arm, seed)
    source = OUT / "review_inputs" if pilot else OUT
    agent.load(source / arm / f"seed{seed}/last")
    model = joblib.load(base.ROOT / "e225/feedback.joblib")
    for split, world in ([("train", "raw")] if pilot else
                         [("dev", "raw"), ("dev", "refit"), ("train", "raw")]):
        dest = folder / f"{split}_{world}.npz"
        if dest.exists():
            continue
        train, dev, env, floor = base.world(world)
        dates, members = (train, list(range(4))) if split == "train" else (dev, [4])
        eps = [(day, member) for day in dates for member in members]
        env.reset(eps)
        _, clean, _ = base.roll(agent, env, model, floor, False)
        metrics = [base.metrics(clean)]
        audit = []
        if not pilot:
            # Evaluate two draws per simulation batch with common noise for same-day members.
            for start in range(0, 8, 2):
                jitter = np.concatenate([np.repeat(np.random.default_rng(23100 + i).normal(
                    0, .001, size=(len(dates), 7)), len(members), axis=0) for i in (start, start+1)])
                env.reset(eps * 2)
                _, trace, actions = base.roll(agent, env, model, floor, False, multiplier_noise=jitter)
                metrics.extend(np.split(base.metrics(trace), 2))
                audit.append(trace[[0, len(eps)]])
        tmp = dest.with_suffix(".part.npz")
        np.savez_compressed(tmp, day=[d for d,m in eps], member=[m for d,m in eps],
                            clean=clean, metrics=metrics, perturbation_examples=np.array(audit))
        tmp.replace(dest)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare()
    else:
        arm, seed = sys.argv[2], int(sys.argv[3])
        if cmd == "train":
            base.train_agent(arm, seed, terminal_cost=lambda h, ref: 5 * signed(h, ref))
        elif cmd in ("evaluate", "pilot"):
            evaluate(arm, seed, cmd == "pilot")
        else:
            raise ValueError(cmd)
