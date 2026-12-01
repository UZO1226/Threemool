"""Replay history policies and deterministic proposals under the e218 conditional floor."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("conditional_floor", HERE.parent / "e218/replay.py")
parent = module_from_spec(spec)
spec.loader.exec_module(parent)
choices, park = parent.choices, parent.park


def rollout(env, episodes, table, request, path):
    if path.exists():
        return
    obs = env.reset(episodes)
    trace = {key: [] for key in ("before", "requested", "air", "nh4", "max_do")}
    for _ in range(95):
        current = obs[:, 0].copy()
        band = np.searchsorted(parent.BINS, current, side="left")
        proposal = request(obs, table[band])
        flow = np.maximum(proposal, table[band, 0])
        obs, _, _, done, info = env.step(park.air_to_action(flow))
        values = (current, proposal, info["air"], env.state[:, 0], env.state[:, 2:].max(1))
        for series, value in zip(trace.values(), values):
            series.append(value.copy())
    assert done
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **{k: np.stack(v, 1) for k, v in trace.items()},
                        day=[d for d, _ in episodes], member=env.member, quantiles=table)
    tmp.replace(path)
    print(path.relative_to(path.parents[3]), flush=True)


def run(root, world, seed):
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    _, prep = choices.folds.paths(root / "e139/main", 108)
    split, days = choices.folds.load_days(prep / "data.pkl")
    table = parent.limits(days, split["train"])
    dyn = choices.trial.fast.FastDynamics((prep if world == "raw" else root / "e198/prefix108") / "surrogate.pkl")
    if seed is not None:
        sys.path.insert(0, str(HERE.parent / "e174"))
        import history as h
        agents = {}
        for arm in ("ppo", "frozen", "full"):
            agent = h.factory(arm, seed, h.prep, h.base.common.config(66))
            agent.load(h.OUT / arm / f"seed_{seed}/model_final")
            agents[arm] = agent
    else:
        predictive = choices.trial.fast.Dynamics(prep / "surrogate.pkl")
        for member in predictive.models:
            for i, model in enumerate(member):
                member[i] = park.LeafTable(model)
    fit = pd.read_csv(HERE.parent / "e214/dates.csv").query("replay_free").day.tolist()
    for label, dates in (("early", split["val"]), ("fit", fit)):
        cls = choices.trial.fast.BatchEnv if seed is None else h.HistoryEnv
        env = cls({d: days[d] for d in dates}, dyn)
        episodes = choices.old.all_episodes(dates, 5)
        folder = root / "e219" / label / world
        if seed is not None:
            for arm, agent in agents.items():
                def proposal(obs, bands):
                    return park.action_to_air(agent.act_det(obs)[:, 0])
                rollout(env, episodes, table, proposal, folder / f"s{seed}/{arm}.npz")
        else:
            def rule(obs, bands):
                command = park.air_to_action(bands[:, 0])
                change = np.select([obs[:, 0] >= 4, obs[:, 0] <= 2], [.25, -.25])
                return park.action_to_air(np.clip(command + change, -1, 1))
            rollout(env, episodes, table, rule, folder / "lookup/q05_rule.npz")
            if label == "early":
                for index, arm in enumerate(("q05_shield", "median_shield")):
                    guard = park.brake(predictive)
                    def shield(obs, bands):
                        command, _ = guard(obs, park.air_to_action(bands[:, index]), env)
                        return park.action_to_air(command)
                    rollout(env, episodes, table, shield, folder / f"lookup/{arm}.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("world", choices=("raw", "refit"))
    parser.add_argument("seed", type=int, nargs="?", choices=range(8))
    args = parser.parse_args()
    run(args.root, args.world, args.seed)
