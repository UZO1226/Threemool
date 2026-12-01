"""Reconstruct paired returns by episode and check the archived output-head derivatives."""
import argparse
from pathlib import Path

import numpy as np
import torch

from update_pair import BINS, HORIZONS, HistoricalStudy, SIGMA, WORLDS, paired_costs


def episode_costs(flow, state, start, stop):
    water = state[start:stop]
    return np.array([
        sum(flow[start:stop]) / 4,
        15 * np.count_nonzero(water[:, 0] > 4),
        15 * np.count_nonzero(np.any(water[:, 2:5] > 2, axis=1)),
    ])


def check(study, source, output, world, index, require_fit):
    lo, hi = BINS[index]
    with np.load(source / "basis.npz") as f:
        basis, center = f["basis"], f["center"]
    with np.load(source / f"{world}_baseline.npz") as f:
        base_obs, base_flow = f["observations"], f["air"]
        days, members = f["day"], f["member"]
    with np.load(output / f"{world}_stratum{index}.npz") as f:
        start, radius = f["time"], f["radius"]
        flow, state, requests = f["supplied"], f["next_state"], f["proposal"]
        np.testing.assert_array_equal(days, f["day"])
        np.testing.assert_array_equal(members, f["member"])
        np.testing.assert_array_equal(f["signs"], [1, -1])
        obs = base_obs[np.arange(len(days)), start]
        np.testing.assert_array_equal(obs, f["branch_observation"])
    assert np.all((lo <= start) & (start < hi)) and np.all(radius > 0)
    assert np.isfinite(flow).all() and np.isfinite(state).all() and np.isfinite(requests).all()
    assert flow.shape == requests.shape == (2, 60, 95) and state.shape == (2, 60, 95, 5)
    with torch.no_grad():
        norm = study.agent._t(study.agent.obs_normalizer(obs))
        mu = study.agent.dist(norm).mean.flatten().numpy().astype(float)
        hidden = study.agent.pi[:-1](study.agent.policy_input(norm)).double()
    signs = np.array([1., -1.])[:, None]
    np.testing.assert_allclose(requests[:, np.arange(len(days)), start],
                               np.clip(mu + signs * SIGMA * radius, -1, 1), rtol=0, atol=5e-7)
    # Differentiate the reconstructed linear output layer in its original hidden coordinates.
    coefficient = torch.zeros(len(center) + 1, dtype=torch.float64, requires_grad=True)
    weight = coefficient[1:] @ torch.from_numpy(basis)
    change = hidden @ weight + coefficient[0] - weight @ torch.from_numpy(center)
    fit_path = output / "fit.npz"
    if require_fit and not fit_path.is_file():
        raise FileNotFoundError(fit_path)
    slopes = None
    if fit_path.is_file():
        with np.load(fit_path) as f:
            np.testing.assert_array_equal(f["methods"], list(HORIZONS))
            slopes = f["slopes"][list(WORLDS).index(world), index]
    equal = flow[0, np.arange(len(days)), start] == flow[1, np.arange(len(days)), start]
    for i, t in enumerate(start):
        for k in range(2):
            np.testing.assert_array_equal(flow[k, i, :t], base_flow[i, :t])
        end = 95 if equal[i] else t
        np.testing.assert_array_equal(state[0, i, :end], state[1, i, :end])
    for j, (method, horizon) in enumerate(HORIZONS.items()):
        differences = []
        for i, t in enumerate(start):
            stop = min(95, t + horizon)
            plus, minus = [episode_costs(flow[k, i], state[k, i], t, stop) for k in range(2)]
            differences.append(plus - minus)
        differences = np.asarray(differences)
        np.testing.assert_allclose(differences, paired_costs(flow, state, start, horizon), rtol=1e-11, atol=2e-10)
        assert not differences[equal].any()
        if slopes is not None:
            weighted = change @ torch.from_numpy(differences)
            for cost in range(3):
                derivative, = torch.autograd.grad(weighted[cost], coefficient, retain_graph=True)
                derivative *= ((hi - lo) / len(days)) / (SIGMA * np.sqrt(2 * np.pi))
                np.testing.assert_allclose(derivative.numpy(), slopes[j, cost], atol=2e-7, rtol=1e-10)
        counts = np.count_nonzero(differences, axis=0)
        print(study.seed, world, index, method, len(start), equal.sum(), *counts,
              "fit verified" if slopes is not None else "returns verified", flush=True)
    # Average each entire day's after-states first, including the shared prefix.
    # This independently checks the per-day units of the optional concentration fit.
    levels = state[:,:,:,0].mean(axis=2)
    difference = torch.from_numpy(levels[0] - levels[1])
    per_day = (hi-lo) * (change*difference).mean() / (SIGMA*np.sqrt(2*np.pi))
    derivative, = torch.autograd.grad(per_day,coefficient)
    return derivative.numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int, choices=range(10, 15))
    p.add_argument("--world", choices=WORLDS)
    p.add_argument("--stratum", type=int, choices=range(4))
    p.add_argument("--require-fit", action="store_true")
    p.add_argument("--concentration-fit",type=Path,help="e277 seed fit file to check across all time strata")
    args = p.parse_args()
    if args.concentration_fit is not None and args.stratum is not None:
        p.error("The daily concentration gradient uses all four strata.")
    study = HistoricalStudy(args.seed, args.out)
    for world in ([args.world] if args.world else WORLDS):
        derivatives=[]
        for index in ([args.stratum] if args.stratum is not None else range(4)):
            derivatives.append(check(study, args.source / f"s{args.seed}", study.out, world, index, args.require_fit))
        if args.concentration_fit is not None:
            with np.load(args.concentration_fit) as f:
                expected=f["mean"][list(WORLDS).index(world)]
            np.testing.assert_allclose(np.sum(derivatives,axis=0),expected,atol=1e-10,rtol=1e-10)
            print(study.seed,world,"65 daily mean NH4 derivatives verified",flush=True)
