"""Independently rebuild the frozen head and replay both water trajectories in sklearn."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e282.response import HistoricalStudy, Dynamics, park, outcomes
from darrow_env import BatchEnv


@torch.no_grad()
def replay(results, seed, world, stage, size):
    out = results / "e282_sensor_mapping"
    study = HistoricalStudy(seed, out)
    agent = study.agent
    layer = agent.pi[-1]
    before_w, before_b = layer.weight.clone(), layer.bias.clone()
    with np.load(results / f"e280_interior/s{seed}/quadratic/extra/proposal.npz") as a:
        coef = a["coefficient"]
    with np.load(results / f"e272_actor_gradient/s{seed}/basis.npz") as a:
        shift = coef[1:] @ a["basis"]
        offset = coef[0] - shift @ a["center"]
    plant = BatchEnv(study.days, Dynamics(out / world / "corrected.pkl"))
    episodes = park.choices.old.all_episodes(study.dates[stage], 5)
    for alpha in (0., size):
        layer.weight.copy_(before_w + agent._t(alpha * shift))
        layer.bias.copy_(before_b + agent._t(alpha * offset))
        archived = out / f"s{seed}" / world / "corrected" / stage / f"{alpha:g}.npz"
        with np.load(archived) as f:
            assert list(zip(f["day"], f["member"])) == list(episodes)
            air, nh4, oxygen, costs = (f[k] for k in ("air","nh4","max_do","outcomes"))
        observed = plant.reset(episodes)
        shield = park.brake(study.forecast)
        for t in range(plant.T):
            proposed = agent.act_det(observed).ravel()
            applied, _ = shield(observed, proposed, plant)
            observed, _, _, _, info = plant.step(applied)
            np.testing.assert_array_equal(info["air"], air[:, t])
            np.testing.assert_array_equal(plant.state[:, 0], nh4[:, t])
            np.testing.assert_array_equal(plant.state[:, 2:].max(axis=1), oxygen[:, t])
        np.testing.assert_array_equal(outcomes(air, nh4, oxygen), costs)
        print(seed, world, stage, alpha, "matched air, NH4, and maximum DO at", air.size,
              "transitions each", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("seed", type=int, choices=(10,13))
    p.add_argument("world", choices=("raw","refit"))
    p.add_argument("stage", choices=("fit","check","early","late"))
    p.add_argument("scale", type=float, choices=(1.,.5,.25))
    a = p.parse_args()
    replay(a.results, a.seed, a.world, a.stage, a.scale)
