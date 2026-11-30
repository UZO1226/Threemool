"""History-conditioned FCSRL in the unchanged e50 development environment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e172"))
from train_frozen import base, fast, load_development, prep, root, same, weights
from behavior import PriorFCSRL, PriorPPO
from fcsrl.utils import DiscDist
from fcsrl.utils.misc import cosine_sim_loss
from collect_history import collect

OUT = root / "e174/main"
ARMS = ("ppo", "frozen", "full", "offset")


class HistoryEnv(fast.BatchEnv):
    def reset(self, episodes):
        obs = super().reset(episodes)
        self.past = [obs[:, 0].copy() for _ in range(4)]
        return self.with_history(obs)

    def with_history(self, obs):
        return np.column_stack([obs, obs[:, 0]-self.past[-1], obs[:, 0]-self.past[0]])

    def step(self, action):
        old_nh4 = self.state[:, 0].astype(np.float32)
        self.past = [*self.past[1:], old_nh4]
        obs, reward, cost, done, info = super().step(action)
        return self.with_history(obs), reward, cost, done, info


class Prior11:
    def prior_action(self, normalized_obs):
        return super().prior_action(normalized_obs[:, :11])


class HistoryPPO(Prior11, PriorPPO):
    pass


class HistoryFCSRL(Prior11, PriorFCSRL):
    def score_offset(self, obs):
        # Subtract the trend predictor's zero-trend logits. Its intercept cancels.
        with torch.no_grad():
            return F.linear(obs[:, -2:], self.trend.weight)

    @torch.no_grad()
    def next_feasibility(self, obs):
        if self.arm != "offset":
            return super().next_feasibility(obs)
        obs = self._t(obs)
        logits = self.feasi_head(self.fixed_encoder.zs(obs)) + self.score_offset(obs)
        return DiscDist(logits, self.bucket_low, self.bucket_high, self.n_buckets).mean().cpu().numpy().reshape(-1)

    def update_aux(self, buf, idx):
        if self.arm == "frozen":
            return super().update_aux(buf, idx)
        indices = idx.cpu().numpy()
        obs = self._t(buf["obs"][indices])
        obs_next = self._t(buf["obs_next"][indices])
        action = self._t(buf["act_exec"][indices])
        target = self._t(buf["feasi"][indices]).reshape(1, -1, 1)
        # Same train_encoder computation as czp16/FCSRL at d882b91.
        with torch.no_grad():
            projection_target = self.proj_layer(self.fixed_encoder.zs(obs_next))
        z = self.encoder.zsa(self.encoder.zs(obs), action)
        projected = self.post_proj(self.proj_layer(z))
        dyn_loss = -cosine_sim_loss(projected, projection_target).mean()
        logits = self.feasi_head(z)
        offset = self.score_offset(obs)
        if self.arm == "offset":
            logits = logits + offset
        dist = DiscDist(logits.unsqueeze(0), self.bucket_low, self.bucket_high, self.n_buckets)
        feasi_loss = -dist.log_prob(target).mean()
        encoder_loss = .5 * dyn_loss + feasi_loss
        self.encoder_optim.zero_grad()
        encoder_loss.backward()
        self.encoder_optim.step()
        trend_dist = DiscDist(self.trend(obs[:, -2:]).unsqueeze(0), self.bucket_low, self.bucket_high, self.n_buckets)
        trend_loss = -trend_dist.log_prob(target).mean()
        self.trend_optim.zero_grad()
        trend_loss.backward()
        self.trend_optim.step()
        return {"encoder": encoder_loss.item(), "encoder_dynamics": dyn_loss.item(),
                "encoder_pred_feasi": feasi_loss.item(), "trend_loss": trend_loss.item(),
                "offset_rms": offset.square().mean().sqrt().item()}

    def save(self, path):
        super().save(path)
        torch.save(self.trend.state_dict(), Path(path) / "trend.pt")

    def load(self, path):
        super().load(path)
        self.trend.load_state_dict(torch.load(Path(path) / "trend.pt", weights_only=True, map_location=self.dev))


def factory(arm, seed, prepared, config):
    original = base.common.make_agent("ppo", seed, prepared, config)
    torch.manual_seed(seed)
    np.random.seed(seed)
    cls = HistoryPPO if arm == "ppo" else HistoryFCSRL
    agent = cls(13, 1, config=config)
    agent.prior = original.prior
    norm = original.obs_normalizer.state()
    norm["mean"] += [0., 0.]
    norm["m2"] += [norm["m2"][0]] * 2
    agent.obs_normalizer.load(norm)
    with torch.no_grad():
        agent.pi[-1].weight.zero_()
        agent.pi[-1].bias.zero_()
    if arm != "ppo":
        agent.arm = arm
        agent.repr_config = replace(agent.repr_config, frozen=(arm=="frozen"))
        with torch.random.fork_rng(devices=[]):
            agent.trend = nn.Linear(2, agent.n_buckets)
        nn.init.zeros_(agent.trend.weight)
        nn.init.zeros_(agent.trend.bias)
        agent.trend_optim = torch.optim.Adam(agent.trend.parameters(), lr=3e-4)
    return agent


def check():
    OUT.mkdir(parents=True, exist_ok=True)
    splits, days = load_development(None)
    env = HistoryEnv(days, fast.FastDynamics(prep / "surrogate.pkl"))
    episodes = [(d, i) for i, d in enumerate(splits["train"][:5])]
    config = base.common.config(66)
    obs = env.reset(episodes)
    raw = base.common.make_agent("ppo", 0, prep, config)
    for arm in ARMS:
        test = factory(arm, 0, prep, config)
        np.testing.assert_allclose(raw.act_det(obs[:, :11]), test.act_det(obs), atol=1e-7, rtol=0)
    actual = [obs[:, 0].copy()]
    for t in range(1, 8):
        obs, *_ = env.step(np.zeros(5))
        actual.append(obs[:, 0].copy())
        for col, lag in [(-2, 1), (-1, 4)]:
            np.testing.assert_array_equal(obs[:, col], actual[t]-actual[max(0,t-lag)])
    assert not env.reset(episodes)[:, -2:].any()
    a = factory("full", 0, prep, config)
    b = factory("offset", 0, prep, config)
    for name in ("encoder", "fixed_encoder", "pi", "vr", "vc", "prior", "trend"):
        assert same(a, name, weights(b, name))
    torch.manual_seed(7)
    buf, diag = collect(a, config, env, splits["train"], np.random.default_rng(0))
    torch.manual_seed(7)
    other, diag2 = collect(b, config, env, splits["train"], np.random.default_rng(0))
    assert diag == diag2
    for name in buf:
        np.testing.assert_array_equal(buf[name], other[name])
    # Verify the full arm implements the upstream encoder update before adding offsets.
    ordinary = factory("full", 0, prep, config)
    idx = torch.arange(192)
    src = PriorFCSRL.update_aux(ordinary, buf, idx)
    result = a.update_aux(buf, idx)
    for name in ("encoder", "encoder_dynamics", "encoder_pred_feasi"):
        np.testing.assert_allclose(result[name], src[name], atol=1e-7, rtol=0)
    assert same(a, "encoder", weights(ordinary, "encoder"))
    early = b.update_aux(buf, idx)
    assert early["offset_rms"] == 0 and b.score_offset(b._t(buf["obs"][:192])).abs().max() > 0
    assert not b.score_offset(torch.zeros(1, 13)).any()
    base.save(OUT/"check.json",dict(initial_collection_equal=True, original_encoder_step_exact=True,
                                   causal_history_verified=True, nonzero_offset_after_update=True))


def train(key):
    arm, seed = key
    dest = OUT / arm / f"seed_{seed}"
    args = argparse.Namespace(method=arm, seed=seed, out=dest, prepared=prep, updates=66)
    with patch.object(base.e30, "BatchEnv", HistoryEnv), patch.object(base.e30, "collect", collect):
        base.e30.train(args, load_data=load_development, dynamics=fast.FastDynamics, agent_factory=factory)
    agent = factory(arm, seed, prep, base.common.config(66))
    actor = weights(agent, "pi")
    initial = weights(agent, "fixed_encoder") if arm != "ppo" else None
    agent.load(dest / "model_final")
    assert not same(agent, "pi", actor)
    if arm != "ppo":
        assert same(agent, "fixed_encoder", initial) == (arm == "frozen")
    base.save(dest / "audit.json", dict(steps=401280, arm=arm, seed=seed, reloaded=True))
    print("completed", arm, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "run"])
    p.add_argument("--jobs", type=int, default=5)
    args = p.parse_args()
    torch.set_num_threads(1)
    base.DeviceConfig().select_device(-1)
    if args.mode == "check":
        check()
    else:
        assert (OUT/"check.json").exists()
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(train, [(arm,s) for s in range(8) for arm in ARMS]))
