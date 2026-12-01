"""Recover the observation strictly before the one scheduled command."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e250"))
import opportunities as e250


@torch.no_grad()
def extract(prefix, seed, model, source, out):
    env, _, episodes, policy, _, _ = e250.choices.load(prefix, seed)
    key = f"{prefix}_{seed}_{model}"
    archived = pd.read_csv(source / (key + ".csv"), float_precision="round_trip")
    base = archived[archived.arm == "base"].reset_index(drop=True)
    assert list(zip(base.day, base.member)) == list(episodes)
    times = base.t.to_numpy()
    _, prep = e250.choices.folds.paths(e250.choices.ROOT / "e139/main", prefix)
    if model == "interpolated":
        dyn = e250.choices.trial.fast.Dynamics(prep / "surrogate.pkl")
        for models in dyn.models:
            for j, tree in enumerate(models):
                models[j] = e250.shield.LeafTable(tree)
        guard = e250.shield.brake(dyn)
    else:
        archive = e250.choices.ROOT / f"e193/p{prefix}_s{seed}/shield_selector.npz"
        with np.load(archive) as frozen:
            original_air = frozen["air"]
            np.testing.assert_array_equal(frozen["day"], base.day)
            np.testing.assert_array_equal(frozen["member"], base.member)

    obs = env.reset(episodes)
    x = np.full_like(obs, np.nan)
    flow = np.zeros(len(obs))
    nh_steps = np.zeros(len(obs), dtype=int)
    do_steps = np.zeros_like(nh_steps)
    proposed = np.full(len(obs), np.nan)
    executed = np.full(len(obs), np.nan)
    for t in range(env.T):
        chosen = times == t
        action = policy.act_det(obs)[:, 0]
        x[chosen] = obs[chosen]
        proposed[chosen] = e250.shield.action_to_air(action[chosen])
        if model == "raw":
            air = original_air[:, t]
            zone = env.x["frac"][:, t] * air[:, None]
            env.state = env.dyn.step(env.state, env.x["exo"][:, t], zone, env.prev_zone, env.member)
            env.t, env.prev_air, env.prev_zone = t + 1, air, zone
            obs = env.obs()
        else:
            command, _ = guard(obs, action, env)
            obs, air = e250.advance(env, model, command)
        executed[chosen] = air[chosen]
        flow += air * .25
        nh_steps += env.state[:, 0] > 4
        do_steps += env.state[:, 2:].max(axis=1) > 2
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(proposed, base.proposed)
    np.testing.assert_array_equal(executed, base.executed)
    np.testing.assert_allclose(flow, base.air, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(15 * nh_steps, base.nh_minutes)
    np.testing.assert_array_equal(15 * do_steps, base.do_minutes)
    agent = policy.agent
    inputs = agent._t(agent.obs_normalizer(x))
    enc = agent.fixed_encoder
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(16100 + seed)
        random_enc = deepcopy(enc)
        for layer in random_enc.modules():
            if isinstance(layer, (torch.nn.Linear, torch.nn.LayerNorm)):
                layer.reset_parameters()
    dest = out / (key + ".npz")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, obs=x, proposed=proposed, z=enc.zs(inputs).cpu().numpy(),
                        random_z=random_enc.zs(inputs).cpu().numpy(),
                        day=base.day.to_numpy(dtype=str), member=base.member.to_numpy(), t=times)
    print(key, "matched reference", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("prefix", type=int, choices=(108,148))
    p.add_argument("seed", type=int, choices=range(10,15))
    p.add_argument("model", choices=("raw","interpolated"))
    args = p.parse_args()
    torch.set_num_threads(1)
    e250.choices.base.DeviceConfig().select_device(-1)
    extract(args.prefix, args.seed, args.model, args.source, args.out)
