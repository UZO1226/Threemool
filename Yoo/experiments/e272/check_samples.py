"""Independently reconstruct score gradients and commanded actions from saved state trajectories."""
import argparse
from pathlib import Path

import numpy as np
import torch

from score_samples import HistoricalStudy, SIGMA


@torch.no_grad()
def audit(out, seed, world, pair):
    study = HistoricalStudy(seed, out)
    folder = out/f"s{seed}"
    with np.load(folder/"basis.npz") as f:
        center, basis = f["center"], f["basis"]
    with np.load(folder/f"{world}_baseline.npz") as f:
        reference = f["costs"]
    with np.load(folder/f"{world}_pair{pair}.npz") as f:
        obs, noise = f["observations"], f["noise"]
        cost, grad, proposed = f["costs"], f["gradient"], f["proposal"]
        np.testing.assert_array_equal(.25*f["air"], cost[:, :, 0])
    n = len(reference)
    assert len(obs) == 2*n and obs.shape[1] == 95
    np.testing.assert_array_equal(obs[:n, 0], obs[n:, 0])
    np.testing.assert_array_equal(noise[:n], -noise[n:])
    for ep in (0, n-1, n, 2*n-1):
        x = study.head.hidden(obs[ep])
        phi = np.column_stack([np.ones(len(x)), (x-center) @ basis.T])
        after = np.zeros(3)
        reconstructed = np.zeros((3, phi.shape[1]))
        for t in reversed(range(len(x))):
            after += cost[ep,t] - reference[ep % n,t]
            reconstructed += np.outer(after, phi[t]) * noise[ep,t] / SIGMA
        np.testing.assert_allclose(reconstructed, grad[ep], atol=.1, rtol=1e-5)
        norm = study.agent._t(study.agent.obs_normalizer(obs[ep]))
        raw = study.agent.dist(norm).mean.numpy().ravel()
        np.testing.assert_allclose(np.clip(raw+SIGMA*noise[ep], -1, 1), proposed[ep], atol=1e-6, rtol=0)
    print(seed, world, pair, "proposals, rewards and gradient direction reconstructed",
          "coordinates", grad.shape[-1])


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("seed",type=int)
    p.add_argument("world",choices=("raw","refit"))
    p.add_argument("pair",type=int,choices=range(4))
    a=p.parse_args()
    audit(a.out,a.seed,a.world,a.pair)
