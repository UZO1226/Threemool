"""Rebuild a candidate head and reproduce its fit trajectories with the sklearn plant."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from search import HistoricalStudy, WORLDS
from darrow_env import BatchEnv, Dynamics
from score_samples import park


@torch.no_grad()
def replay_candidate(source, output, seed, candidate, world):
    study = HistoricalStudy(seed, output)
    with np.load(candidate / "proposal.npz") as proposal, np.load(source / f"s{seed}/basis.npz") as features:
        coefficient = proposal["coefficient"]
        size = 0. if "duplicate" in proposal and int(proposal["duplicate"]) == 0 else 1.
        shift = coefficient[1:] @ features["basis"]
        offset = coefficient[0] - shift @ features["center"]
    policy = study.agent
    original_layer = deepcopy(policy.pi[-1])
    policy.pi[-1].weight.add_(policy._t(shift))
    policy.pi[-1].bias.add_(float(offset))

    model = study.prep / "surrogate.pkl" if world == "raw" else source.parent / "e198/prefix108/surrogate.pkl"
    plant = BatchEnv(study.days, Dynamics(model))
    episodes = park.choices.old.all_episodes(study.dates["fit"], 5)
    obs = plant.reset(episodes)
    shield = park.brake(study.forecast)
    flows, ammonium, oxygen = [], [], []
    changed_commands = 0
    for _ in range(plant.T):
        normalized = policy._t(policy.obs_normalizer(obs))
        hidden = policy.pi[:-1](policy.policy_input(normalized))
        before = original_layer(hidden).clamp(-1, 1).numpy().ravel()
        proposed = policy.act_det(obs)[:, 0]
        changed_commands += np.count_nonzero(before != proposed)
        action, _ = shield(obs, proposed, plant)
        obs, _, _, _, info = plant.step(action)
        flows.append(info["air"].copy())
        ammonium.append(plant.state[:, 0].copy())
        oxygen.append(plant.state[:, 2:].max(axis=1))
    flow, nh4, max_do = (np.stack(trace, axis=1) for trace in (flows, ammonium, oxygen))
    totals = np.column_stack([np.add.accumulate(.25 * flow, axis=1)[:, -1],
                              15 * (nh4 > 4).sum(axis=1), 15 * (max_do > 2).sum(axis=1)])
    study.out = candidate
    with np.load(study.run_path("fit", [size, 0., 0.], world)) as measured:
        assert list(zip(measured["day"], measured["member"])) == list(episodes)
        np.testing.assert_array_equal(measured["theta"], [size, 0., 0.])
        np.testing.assert_array_equal(measured["nh4"], nh4)
        np.testing.assert_array_equal(measured["outcomes"], totals)
    with np.load(source / f"s{seed}/{world}_baseline.npz") as baseline:
        assert list(zip(baseline["day"], baseline["member"])) == list(episodes)
        changed_flows = np.count_nonzero(flow != baseline["air"])
    print(f"seed={seed} candidate={candidate.relative_to(output)} world={world} "
          f"matched_nh4={nh4.size} matched_daily_costs={totals.size} "
          f"different_proposals_same_state={changed_commands} "
          f"different_supplied_flows_paired_trajectories={changed_flows}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("seed", type=int, choices=range(10,15))
    parser.add_argument("method", help="Method directory containing a stored proposal")
    parser.add_argument("index", choices=[*map(str, range(8)), "extra"])
    parser.add_argument("world", choices=WORLDS)
    args = parser.parse_args()
    name = "extra" if args.index == "extra" else f"candidate{args.index}"
    candidate = args.output / f"s{args.seed}" / args.method / name
    replay_candidate(args.source, args.output, args.seed, candidate, args.world)
