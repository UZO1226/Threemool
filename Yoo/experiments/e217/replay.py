"""Replay native, feedback and shield policies with a training-record airflow floor."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("limited_guard", HERE.parent / "e213/replay.py")
prior = module_from_spec(spec)
spec.loader.exec_module(prior)
choices, park = prior.choices, prior.park


def reference(root, split, world, seed, arm):
    cell = f"{world}/p108_s{seed}"
    if split == "fit":
        name = {"actor": "actor", "rule": "two_sided"}[arm]
        return root / f"e214/{world}/s{seed}/{name}.npz"
    return root / {"actor": f"e199/{cell}/actor_1000.npz",
                   "rule": f"e211/{cell}/rule_40_250_1.npz",
                   "shield": f"e201/{cell}/shield_actor_1000.npz"}[arm]


def run(root, world, seed):
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    fold, prep = choices.folds.paths(root / "e139/main", 108)
    splits, days = choices.folds.load_days(prep / "data.pkl")
    floor = np.quantile(np.stack([days[d]["air"] for d in splits["train"]]), .01)
    assert abs(floor - 2078.89558973) < 1e-6
    path = prep if world == "raw" else root / "e198/prefix108"
    dynamics = choices.trial.fast.FastDynamics(path / "surrogate.pkl")
    if seed is not None:
        agent = choices.trial.factory("fcsrl", seed, prep, choices.base.common.config(66))
        agent.load(fold / f"fcsrl/seed_{seed}/model_final")
        guard_dyn = choices.trial.fast.Dynamics(prep / "surrogate.pkl")
        for member in guard_dyn.models:
            for i, tree in enumerate(member):
                member[i] = park.LeafTable(tree)
    for split, dates in (("early", splits["val"]), ("fit", splits["train"])):
        env = choices.trial.fast.BatchEnv({d: days[d] for d in dates}, dynamics)
        episodes = choices.old.all_episodes(dates, 5)
        cell = root / f"e217/{split}/{world}" / ("record" if seed is None else f"s{seed}")
        cell.mkdir(exist_ok=True, parents=True)
        arms = ["record", "record_floor"] if seed is None else ["actor", "rule"]
        if seed is not None and split == "early":
            arms.append("shield")
        for arm in arms:
            file = cell / (arm + ".npz")
            if file.exists():
                continue
            obs = env.reset(episodes)
            if arm == "shield":
                guard = park.brake(guard_dyn)
            trace = {k: [] for k in ("requested", "air", "nh4", "max_do")}
            for t in range(95):
                if seed is None:
                    request = env.x["air"][:, t]
                else:
                    action = agent.act_det(obs)[:, 0]
                    if arm == "rule":
                        action = np.clip(action + np.select([obs[:, 0] >= 4, obs[:, 0] <= 2],
                                                            [.25, -.25], default=0.), -1, 1)
                    elif arm == "shield":
                        action, _ = guard(obs, action, env)
                    request = park.action_to_air(action)
                executed = request if arm == "record" else np.maximum(request, floor)
                obs, _, _, done, info = env.step(park.air_to_action(executed))
                for name, value in zip(trace, (request, info["air"], env.state[:, 0], env.state[:, 2:].max(1))):
                    trace[name].append(value.copy())
            assert done
            data = {k: np.stack(values, axis=1) for k, values in trace.items()}
            if seed is not None:
                with np.load(reference(root, split, world, seed, arm)) as z:
                    cut = (data["requested"] < floor - 1e-8).cumsum(1) > 0
                    before = np.c_[np.ones(len(cut), bool), ~cut[:, :-1]]
                    np.testing.assert_allclose(data["requested"][before], z["air"][before], atol=1e-7, rtol=0)
                    for k in ("nh4", "max_do"):
                        np.testing.assert_allclose(data[k][~cut], z[k][~cut], atol=1e-7, rtol=0)
            tmp = file.with_suffix(".part.npz")
            np.savez_compressed(tmp, **data, day=[d for d, _ in episodes], member=env.member, floor=floor)
            tmp.replace(file)
            print(split, world, seed, arm, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("world", choices=("raw", "refit"))
    p.add_argument("seed", nargs="?", type=int, choices=range(10, 15))
    a = p.parse_args()
    run(a.root, a.world, a.seed)
