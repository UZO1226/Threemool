"""Limit the final Park correction relative to the native FCSRL proposal."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("guard_reference", HERE.parent / "e201/run.py")
source = module_from_spec(spec)
spec.loader.exec_module(source)
choices, park = source.choices, source.park


def run(root, prefix, seed, world):
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    cell = Path(world) / f"p{prefix}_s{seed}"
    dest = root / "e213" / cell
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "limited.npz"
    if path.exists():
        return
    env, _, episodes, policy, _, _ = choices.load(prefix, seed)
    _, prep = choices.folds.paths(root / "e139/main", prefix)
    dyn = choices.trial.fast.Dynamics(prep / "surrogate.pkl")
    for member in dyn.models:
        for i, tree in enumerate(member):
            member[i] = park.LeafTable(tree)
    guard = park.brake(dyn)
    if world == "refit":
        env.dyn = choices.trial.fast.FastDynamics(root / f"e198/prefix{prefix}/surrogate.pkl")
    trace = {k: [] for k in ("proposed_air", "guard_air", "air", "nh4", "max_do")}
    obs = env.reset(episodes)
    for _ in range(env.T):
        proposed = choices.old.scale(policy.agent.act_det(obs)[:, 0], 1000)
        requested, _ = guard(obs, proposed, env)
        center = proposed.astype(float)
        action = np.clip(requested, center - .25, center + .25)
        obs, _, _, done, info = env.step(action)
        values = (park.action_to_air(center), park.action_to_air(requested), info["air"],
                  env.state[:, 0], env.state[:, 2:].max(1))
        for name, value in zip(trace, values):
            trace[name].append(value.copy())
    assert done
    data = {k: np.stack(v, axis=1) for k, v in trace.items()}
    changed = np.abs(data["air"] - data["guard_air"]) > 1e-7
    before_clip = changed.cumsum(axis=1) == 0
    before_request = np.c_[np.ones(len(episodes), bool), before_clip[:, :-1]]
    with np.load(root / "e201" / cell / "shield_actor_1000.npz") as z:
        for new, old in [("guard_air", "air"), ("proposed_air", "proposed_air")]:
            np.testing.assert_allclose(data[new][before_request], z[old][before_request], atol=1e-7, rtol=0)
        for key in ("air", "nh4", "max_do"):
            np.testing.assert_allclose(data[key][before_clip], z[key][before_clip], atol=1e-7, rtol=0)
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **data, day=np.array([d for d, _ in episodes]), member=env.member)
    tmp.replace(path)
    print(prefix, world, seed, "19,000 transitions", "first-clip checks passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prefix", type=int, choices=(108, 148))
    parser.add_argument("seed", type=int, choices=range(10, 15))
    parser.add_argument("world", choices=("raw", "refit"))
    args = parser.parse_args()
    run(args.root, args.prefix, args.seed, args.world)
