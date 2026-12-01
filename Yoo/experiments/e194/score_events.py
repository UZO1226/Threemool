"""Score archived first favorable cuts using only decision-time model inputs."""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e144"))
import choices


def first_events(folder):
    pairs = pd.read_csv(folder / "pairs.csv.gz", float_precision="round_trip")
    selected = (pairs.loc[pairs.favorable].sort_values(["episode", "t", "action"])
                .drop_duplicates("episode"))
    daily = pd.read_csv(folder / "daily.csv.gz", float_precision="round_trip")
    oracle = daily.query("version == 'current' and mode == 'oracle' and switches == 1")
    keys = ["episode", "day", "member"]
    rows = selected.merge(oracle, on=keys, validate="one_to_one", suffixes=("_hour", "_day"))
    assert len(rows) == len(oracle) == len(selected) and (rows.t == rows['first']).all()
    return rows


@torch.no_grad()
def value(agent, obs):
    return agent.values(agent._t(agent.obs_normalizer(obs)))[1].cpu().numpy().astype(float)


def next_values(env, agent, ids, action):
    fork = copy.copy(env)
    parents = np.repeat(ids, 5)
    fork.member = np.tile(np.arange(5), len(ids))
    for key in ("state", "prev_air", "prev_zone"):
        setattr(fork, key, getattr(env, key)[parents].copy())
    # Persist current exogenous readings in both observations of this one-step fork.
    fork.x = {k: np.repeat(env.x[k][parents, env.t:env.t+1], 2, axis=1)
              for k in ("exo", "frac")}
    fork.t = 0
    obs, _, _, _, _ = fork.step(np.repeat(action, 5))
    return value(agent, obs).reshape(-1, 5).mean(axis=1)


def collect(prefix, seed):
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    env, _, episodes, policy, air, states = choices.load(prefix, seed)
    cfg = choices.ROOT / f"e139/main/prefix{prefix}/fcsrl/seed_{seed}/model_final"
    assert json.loads((cfg / "config.json").read_text())["gamma"] == .99
    assert "vc" in torch.load(cfg / "model.pt", map_location="cpu", weights_only=True)
    events = first_events(choices.ROOT / f"e145/main/p{prefix}_s{seed}")
    output = []
    for t, group in events.groupby("t"):
        env.t = t
        env.state = states[:, t-1] if t else env.x["state"][:, 0]
        env.prev_air = air[:, t-1] if t else env.x["air"][:, 0]
        env.prev_zone = env.prev_air[:, None] * env.x["frac"][:, t-1] if t else env.x["zone"][:, 0]
        ids = group.episode.to_numpy()
        for i, d, m in group[["episode", "day", "member"]].itertuples(index=False, name=None):
            assert str(episodes[i][0]) == d and episodes[i][1] == m
        obs = env.obs()
        act, win, _, _ = choices.proposals(policy, obs)
        original = act[ids, win[ids]]
        lower = act[ids, group.candidate.to_numpy()]
        np.testing.assert_allclose(lower, group.action, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(choices.old.action_to_air(original), air[ids, t])
        assert np.all(lower < original)
        np.testing.assert_allclose((choices.old.action_to_air(lower)-air[ids,t])/4,
                                   group.initial_m3, atol=.005, rtol=0)
        features = np.column_stack((np.repeat(obs, 5, axis=0), act.ravel()))
        rates = policy.risk.predict(features).reshape(len(obs), 5, 2).sum(axis=2)
        gap = rates[ids, group.candidate.to_numpy()] - rates[ids, win[ids]]
        base_value = next_values(env, policy.agent, ids, original)
        lower_value = next_values(env, policy.agent, ids, lower)
        output.append(group.assign(prefix=prefix, seed=seed, nh=env.state[ids, 0],
                                   hour_risk=gap, base_value=base_value, lower_value=lower_value,
                                   delta_v=lower_value-base_value))
    return pd.concat(output, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("prefix", type=int, choices=[108, 148])
    parser.add_argument("seed", type=int, choices=range(10, 15))
    args = parser.parse_args()
    frame = collect(args.prefix, args.seed)
    frame.to_csv(args.out / f"p{args.prefix}_s{args.seed}.csv.gz", index=False)
    print(args.prefix, args.seed, len(frame))
