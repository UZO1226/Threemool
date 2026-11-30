"""Fit matched FCSRL feasibility probes on fixed DARROW policy paths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e172"))
from train_frozen import base, e133, fast, load_development, prep, root
from fcsrl.network import MLP
from fcsrl.utils import DiscDist, soft_update
from fcsrl.utils.misc import cosine_sim_loss

OUT = root / "e173/main"
SOURCES = ("v11", "prefix108", "dofix")
TARGET = "prefix148"
ARMS = ("single", "mixed", "vrex", "frozen", "history")
NAMES = ("obs", "action", "next_obs", "history", "target", "safe")


def models():
    return {"v11": prep / "surrogate.pkl", "dofix": root / "e51/main/corrected_surrogate.pkl",
            **{f"prefix{n}": root / f"e139/main/prefix{n}/prepared/surrogate.pkl" for n in (108, 148)}}


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    splits, days = load_development(None)
    policy = base.common.make_agent("ppo", 0, prep, base.common.config(66))
    hashes = {}
    for world, path in models().items():
        hashes[world] = base.sha(path)
        if world.startswith("prefix"):
            expected = e133.read(path.parent / "manifest.json")["hashes"][path.name]
        elif world == "v11":
            expected = e133.read(e133.REF / "manifest.json")["input_sha256"][path.name]
        else:
            expected = "6feeaf3650cdb2b16f1d42d0628355de2cc2363cf07738a8d123d49c90acef3e"
        assert hashes[world] == expected
        dates = splits["val"] if world == TARGET else splits["train"][:148]
        env = fast.BatchEnv(days, fast.FastDynamics(path))
        obs = env.reset([(d, m) for d in dates for m in range(5)])
        states, actions, costs = [obs.copy()], [], []
        for step in range(95):
            action = policy.act_det(obs)
            obs, _, cost, done, _ = env.step(action[:, 0])
            states.append(obs.copy())
            actions.append(action)
            costs.append(cost)
        assert done
        # Timestep is axis 1. All slices are within each individual day and member.
        state = np.stack(states, axis=1)
        cost = np.stack(costs, axis=1)
        idx = np.arange(4, 92)
        future = np.stack([cost[:, idx+j] for j in range(4)], axis=-1)
        target = np.max(future * (.9 ** np.arange(4)), axis=-1)
        history = np.stack([state[:, idx, 0] - state[:, idx-j, 0] for j in (1, 4)], axis=-1)
        safe = (state[:, idx, 0] <= 4) & (state[:, idx, 2:5].max(axis=-1) <= 2)
        assert np.array_equal((target > 0), future.any(axis=-1))
        reverse = np.zeros_like(target)
        for j in reversed(range(4)):
            reverse = np.maximum(future[:, :, j], .9 * reverse)
        np.testing.assert_allclose(reverse, target)
        post_cost = (state[:, 1:, 0] > 4).astype(int) + (state[:, 1:, 2:5].max(axis=-1) > 2)
        np.testing.assert_array_equal(cost, post_cost)
        normalized = policy.obs_normalizer(state.reshape(-1, 11)).reshape(state.shape)
        columns = [normalized[:, idx], np.stack(actions, axis=1)[:, idx], normalized[:, idx+1],
                   history, target[:, :, None], safe[:, :, None]]
        arrays = {key: value.reshape(-1, value.shape[-1]).astype(np.float32)
                  for key, value in zip(NAMES, columns)}
        assert all(np.isfinite(value).all() for value in arrays.values())
        np.savez_compressed(OUT / f"data_{world}.npz", dates=np.array(dates), **arrays)
    base.save(OUT / "model_hashes.json", hashes)


def load_world(world):
    with np.load(OUT / f"data_{world}.npz") as raw:
        return {k: torch.from_numpy(raw[k]) for k in NAMES}, raw["dates"]


def network(seed):
    agent = base.common.make_agent("fcsrl", seed, prep, base.common.config(66))
    agent.feasi_head = MLP(66, [256, 256], 63)
    return agent


def distribution(agent, latent, history, use_history):
    features = torch.cat([latent, history if use_history else torch.zeros_like(history)], dim=-1)
    return DiscDist(agent.feasi_head(features).unsqueeze(0), -2, 4, 63)


def train(key, steps=512):
    arm, seed = key
    frozen = arm in ("frozen", "history")
    worlds = SOURCES[:1] if arm == "single" else SOURCES
    sources = [load_world(world)[0] for world in worlds]
    agent = network(seed)
    trained = [agent.feasi_head] if frozen else [agent.encoder, agent.proj_layer, agent.post_proj, agent.feasi_head]
    optimizer = torch.optim.Adam([p for m in trained for p in m.parameters()], lr=3e-4)
    rng = np.random.default_rng(seed)
    records = []
    for step in range(steps):
        idx = rng.integers(len(sources[0]["obs"]), size=192 // len(worlds))
        obs, action, nxt, hist, y = (torch.cat([data[k][idx] for data in sources]) for k in NAMES[:5])
        with torch.set_grad_enabled(not frozen):
            z = agent.encoder.zsa(agent.encoder.zs(obs), action)
        pred = distribution(agent, z, hist, arm == "history")
        losses = -pred.log_prob(y.unsqueeze(0)).reshape(len(worlds), -1).mean(dim=1)
        penalty = losses.var(unbiased=False)
        loss = losses.mean()
        if arm == "vrex":
            loss = loss + penalty
        if not frozen:
            with torch.no_grad():
                next_projected = agent.proj_layer(agent.fixed_encoder.zs(nxt))
            projected = agent.post_proj(agent.proj_layer(z))
            loss = loss - .5 * cosine_sim_loss(projected, next_projected).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if not frozen:
            soft_update(agent.fixed_encoder, agent.encoder, .05)
        assert torch.isfinite(loss)
        records.append((step+1, float(loss.detach()), float(penalty.detach())))
    dest = OUT / f"{arm}_{seed}"
    dest.mkdir(exist_ok=True)
    pd.DataFrame(records, columns=["step", "loss", "variance"]).to_csv(dest / "loss.csv", index=False)
    evaluate(agent, arm, dest)
    print(arm, seed, "complete", flush=True)


@torch.no_grad()
def evaluate(agent, arm, dest):
    data, dates = load_world(TARGET)
    scores = []
    for idx in torch.arange(len(data["obs"])).split(1024):
        z = agent.encoder.zsa(agent.encoder.zs(data["obs"][idx]), data["action"][idx])
        scores.append(distribution(agent, z, data["history"][idx], arm == "history").mean().flatten())
    score = torch.cat(scores).numpy().reshape(len(dates), -1)
    y = data["target"].numpy().reshape(score.shape)
    safe = data["safe"].numpy().reshape(score.shape).astype(bool)
    assert score.shape == (40, 5*88) and np.isfinite(score).all()
    np.savez_compressed(dest / "pred.npz", score=score)
    rows = []
    for date, s, t, mask in zip(dates, score, y, safe):
        event = t[mask] > 0
        ap = average_precision_score(event, s[mask]) if len(np.unique(event)) == 2 else np.nan
        rows.append(dict(date=date, safe=mask.sum(), positive=event.sum(), ap=ap, mae=np.abs(s-t).mean()))
    pd.DataFrame(rows).to_csv(dest / "daily.csv", index=False)


def setup():
    torch.set_num_threads(1)
    base.DeviceConfig().select_device(-1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "run", "check"])
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    setup()
    if args.mode == "prepare":
        prepare()
    elif args.mode == "check":
        # Checks only source data and fixed initial logits, without held-model scores.
        batches = [load_world(w)[0] for w in SOURCES]
        assert all(d['obs'].shape == (148*5*88, 11) for d in batches)
        agent = network(0)
        data = batches[0]
        with torch.no_grad():
            z = agent.encoder.zsa(agent.encoder.zs(data['obs'][:64]), data['action'][:64])
            p = distribution(agent, z, data['history'][:64], False)
            losses = -p.log_prob(data['target'][:64].unsqueeze(0))
            assert losses.shape == (1, 64, 1) and losses.repeat(3,1,1).mean((1,2)).var(unbiased=False) == 0
        print("source paths, distribution shapes, identical-domain variance verified")
    else:
        with ProcessPoolExecutor(args.jobs, initializer=setup) as pool:
            list(pool.map(train, [(arm, seed) for seed in range(8) for arm in ARMS]))
