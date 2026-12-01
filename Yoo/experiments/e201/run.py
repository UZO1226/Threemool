"""Evaluate two frozen proposal policies upstream of the same Park actuator filter."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e193"))
import simulate as park

spec = importlib.util.spec_from_file_location("e199_price", HERE.parent / "e199/run.py")
price = importlib.util.module_from_spec(spec)
spec.loader.exec_module(price)
choices = price.choices


def run(root, prefix, seed, world):
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    assert (HERE.parent / "e157/min_brake_park.py").read_bytes() == (HERE.parents[2] / "Park/code/min_brake.py").read_bytes()
    env, _, episodes, policy, _, _ = choices.load(prefix, seed)
    _, prep = choices.folds.paths(choices.ROOT / "e139/main", prefix)
    dyn = choices.trial.fast.Dynamics(prep / "surrogate.pkl")
    for member in dyn.models:
        for i, model in enumerate(member):
            table = park.LeafTable(model)
            x = np.random.default_rng(193).normal(size=(128, model.n_features_in_))
            np.testing.assert_array_equal(table.predict(x), model.predict(x))
            member[i] = table
    if world == "refit":
        env.dyn = choices.trial.fast.FastDynamics(choices.ROOT / f"e198/prefix{prefix}/surrogate.pkl")
    dest = root / world / f"p{prefix}_s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    date = np.array([day for day, _ in episodes])
    for arm, settings in (("shield_selector", (0, -500, -125, 125, 500)), ("shield_actor", price.SCALES)):
        for value in settings:
            path = dest / f"{arm}_{value}.npz"
            if path.exists():
                continue
            guard = park.brake(dyn)
            obs = env.reset(episodes)
            traces = {k: [] for k in ("proposed_air", "air", "nh4", "max_do", "intervened")}
            for t in range(env.T):
                actor = policy.agent.act_det(obs)[:, 0]
                proposed = (choices.old.scale(actor, value) if arm == "shield_actor"
                            else price.priced(policy, obs, actor, value))
                action, used = guard(obs, proposed, env)
                if seed == 10 and t == 0 and value == 0:
                    rows = np.arange(3)
                    slow = park.brake(choices.trial.fast.Dynamics(prep / "surrogate.pkl"))
                    expected, flags = slow(obs[rows], proposed[rows], park._Rows(env, rows))
                    np.testing.assert_array_equal(action[rows], expected)
                    np.testing.assert_array_equal(used[rows], flags)
                obs, _, _, done, info = env.step(action)
                for key, data in zip(traces, (choices.old.action_to_air(proposed), info["air"],
                                              env.state[:, 0], env.state[:, 2:].max(1), used)):
                    traces[key].append(data.copy())
            assert done
            data = {key: np.stack(values, axis=1) for key, values in traces.items()}
            if world == "raw" and arm == "shield_selector" and value == 0:
                with np.load(choices.ROOT / f"e193/{dest.name}/shield_selector.npz") as z:
                    for key, orig in (("air", "air"), ("nh4", "nh"), ("max_do", "do")):
                        np.testing.assert_array_equal(data[key], z[orig])
                    np.testing.assert_array_equal(data["proposed_air"], choices.old.action_to_air(z["input_cmd"]))
            temporary = path.with_suffix(".part.npz")
            np.savez_compressed(temporary, **data, day=date, member=env.member)
            temporary.replace(path)
            print(world, prefix, seed, arm, value, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("prefix", type=int, choices=(108, 148))
    parser.add_argument("seed", type=int, choices=range(10, 15))
    parser.add_argument("world", choices=("raw", "refit"))
    args = parser.parse_args()
    run(args.output, args.prefix, args.seed, args.world)
