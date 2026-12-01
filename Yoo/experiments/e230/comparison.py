"""Test initial exploration width using the paired complete daily trajectories."""
from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
import sys

import joblib
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e229"))
import residual as base

OUT = base.ROOT / "e230"
SOURCE = base.ROOT / "e229"
REVIEW = Path("/tmp/claude-1011/-home-jio/045a4968-5756-45f1-b159-9903ede3b29a/scratchpad/e229_B")
ORIGINAL = base.CONFIG


def config(arm):
    base.CONFIG = replace(ORIGINAL, total_steps=26880,
                          init_log_std=math.log(.05) if arm == "narrow" else ORIGINAL.init_log_std)
    base.OUT = OUT / arm


def prepare():
    for arm in ("wide", "narrow"):
        folder = OUT / arm
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("neutral.npz", "normalizer.json"):
            shutil.copyfile(SOURCE / name, folder / name)
    for seed in range(4):
        label = f"ppo/seed{seed}"
        src = REVIEW / label
        dst = OUT / "wide" / label
        if not (dst / "complete.json").exists():
            if (src / "training.json").exists():
                logs = json.loads((src / "training.json").read_text())
                assert len(logs) == 120
                assert logs[:24] == json.loads((SOURCE / label / "training.json").read_text())
                saved = json.loads((src / "last/config.json").read_text())
                assert saved == replace(ORIGINAL, total_steps=26880).to_dict()
                shutil.copytree(src, dst, dirs_exist_ok=True)
                (dst / "complete.json").write_text(json.dumps(dict(source="review rerun", seed=seed, steps=364800, decisions=26880)))
            else:
                config("wide")
                base.train_agent("ppo", seed)
    config("narrow")
    a = base.make_agent("ppo", 0)
    assert torch.count_nonzero(a.pi[-1].weight) == torch.count_nonzero(a.pi[-1].bias) == 0
    assert abs(a.log_std.exp().item() - .05) < 1e-7
    assert base.CONFIG.n_updates == 120


def assess(seed):
    model = joblib.load(base.ROOT / "e225/feedback.joblib")
    train, _, env, floor = base.world("raw")
    eps = [(d,m) for d in train for m in range(4)]
    with np.load(SOURCE / "neutral.npz") as z:
        assert eps == list(zip(z["day"], z["member"]))
        ref = z["trace"]
    path = OUT / f"paired{seed}.npz"
    archive = {}
    rows = []
    paired_samples = np.load(OUT / f"wide/ppo/seed{seed}/sampled.npy")
    for arm in ("wide", "narrow"):
        config(arm)
        dest = base.OUT / f"ppo/seed{seed}"
        logs = pd.read_json(dest / "training.json")
        assert len(logs) == 120 and logs["update"].tolist() == list(range(1,121))
        samples = np.load(dest / "sampled.npy")
        np.testing.assert_array_equal(samples, paired_samples)
        np.testing.assert_array_equal(samples[:24], np.load(SOURCE / f"ppo/seed{seed}/sampled.npy"))
        agent = base.make_agent("ppo", seed)
        torch.manual_seed(1000+seed)
        first = samples[0]
        env.reset([eps[n] for n in first])
        b, h, act = base.roll(agent, env, model, floor, True, ref[first])
        first_cost = np.mean(b["cost"][-1])
        assert abs(first_cost - logs.cost.iloc[0]) < 1e-10
        archive[arm+"_initial_actions"] = act
        archive[arm+"_initial_trace"] = h
        archive["initial_indices"] = first
        np.testing.assert_allclose(np.sum(b["rew"],axis=0).mean()*1000, logs.sampled_saving_m3.iloc[0], atol=.001)
        initial = agent.pi[-1].weight.detach().clone()
        agent.load(dest / "last")
        assert not torch.equal(initial, agent.pi[-1].weight)
        env.reset(eps)
        _, h, act = base.roll(agent, env, model, floor, False)
        archive[arm] = h
        archive[arm+"_actions"] = act
        v, neutral = base.metrics(h), base.metrics(ref)
        water = ((v[:,1:]-neutral[:,1:])<=base.ALLOW).all(1).mean()
        saving = 100*(1-v[:,0]/neutral[:,0]).mean()
        early = logs.lag.iloc[-20:-10].mean()
        drift = abs(logs.lag.iloc[-10:].mean()-early)/max(early,1e-12)
        cost = logs.cost.iloc[-20:].mean()
        converged = cost <= .15 and drift <= .1
        rows.append(dict(arm=arm, seed=seed, initial_cost=first_cost, cost20=cost,
                         multiplier_drift=drift, converged=converged, strict_cost=cost<=.1,
                         water=water, saving=saving, passed=converged and water>=.8 and saving>=1))
    np.testing.assert_allclose(archive["wide_initial_actions"],np.clip(archive["narrow_initial_actions"]*(math.exp(-.8)/.05),-1,1),atol=2e-7)
    np.savez_compressed(path, **archive, day=[d for d,m in eps], member=[m for d,m in eps])
    pd.DataFrame(rows).to_csv(OUT / f"seed{seed}.csv", index=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare()
    elif cmd == "train":
        config("narrow")
        base.train_agent("ppo", int(sys.argv[2]))
    elif cmd == "assess":
        assess(int(sys.argv[2]))
