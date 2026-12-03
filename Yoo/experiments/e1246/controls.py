"""Compare the water-constrained update with paired sign controls at fixed predicted air."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.linalg import null_space

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1245"))
from direction import SOURCE, allowed_days, old

OUT = Path(os.getenv("E1246_OUT", old.root / "e1246"))
ARMS = ("projected", *(f"control_{i}" for i in range(8)))


def make_controls(seed, air, projected, gram, air_grad):
    constraints = np.stack((gram @ air, air_grad))
    null = null_space(constraints / np.linalg.norm(constraints, axis=1, keepdims=True))
    eigenvalues, eigenvectors = np.linalg.eigh(null.T @ gram @ null)
    indices = np.flatnonzero(eigenvalues > eigenvalues[-1] * 1e-8)[-16:]
    basis = null @ eigenvectors[:, indices]
    coefficients = (basis.T @ gram @ projected) / eigenvalues[indices]
    share = (coefficients**2 @ eigenvalues[indices]) / (projected @ gram @ projected)
    signs = np.random.default_rng(124600 + seed).choice([-1, 1], size=(4, len(indices)))
    paired = np.concatenate((signs, -signs))
    if np.array_equal(air, projected) or share <= 1e-12:
        share = 0.
        coefficients = np.zeros_like(coefficients)
    center = projected - basis @ coefficients
    controls = center + (paired * coefficients) @ basis.T
    steps = np.vstack((projected, controls))
    products = steps @ gram @ steps.T
    np.testing.assert_allclose(products.diagonal(), products[0, 0], atol=1e-12)
    np.testing.assert_allclose(steps @ gram @ air, projected @ gram @ air, atol=1e-12)
    np.testing.assert_allclose(steps @ air_grad, projected @ air_grad, atol=1e-8)
    return dict(steps=steps, center=center, signs=paired, share=share)


@torch.no_grad()
def run(seed):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    with np.load(SOURCE / f"update_{seed}.npz") as z:
        gram = z["gram"]
        grads = z["half"].mean(0)
        air, projected = z["steps"][1:3]
    update = make_controls(seed, air, projected, gram, grads[0])
    steps = update["steps"]
    update["predicted"] = steps @ grads.T
    delta = steps - projected
    update["distances"] = np.sqrt(np.maximum(0, ((delta @ gram) * delta).sum(1)))
    old.put(OUT / f"update_{seed}.npz", update)
    days = allowed_days()[16:]
    _, records = old.load_development(None)
    for world, folder in old.WORLDS.items():
        env = old.HistoryEnv({d: records[d] for d in days}, old.fast.FastDynamics(folder / "surrogate.pkl"))
        values = []
        for step in steps:
            agent = old.load("full", seed)
            layer = agent.pi[-1]
            change = torch.from_numpy(step).to(layer.weight)
            layer.weight.add_(change[:-1].reshape_as(layer.weight))
            layer.bias.add_(change[-1])
            raw = old.rollout(env, days, agent)
            values.append(np.stack([raw[k] for k in ("air", "nh4", "do")], axis=-1))
        with np.load(SOURCE / f"{world}_{seed}.npz") as ref:
            np.testing.assert_array_equal(values[0], ref["values"][2])
        old.put(OUT / f"{world}_{seed}.npz", dict(values=values, arms=ARMS, day=raw["day"], member=raw["member"]))
    print("finished seed", seed, flush=True)


def daily(values):
    count = values.shape[1]
    return np.column_stack((values[..., 0].sum((1, 2)) / (4 * count),
                            (values[..., 1] > 4).sum((1, 2)) * 15 / count,
                            (values[..., 2] > 2).sum((1, 2)) * 15 / count))


def summarize():
    geometry, levels, scores = [], [], []
    for seed in range(8):
        with np.load(OUT / f"update_{seed}.npz") as update:
            for i, arm in enumerate(ARMS):
                geometry.append([seed, arm, update["share"].item(), update["distances"][i], *update["predicted"][i]])
        for world in old.WORLDS:
            with np.load(OUT / f"{world}_{seed}.npz") as z:
                values = z["values"]
            m = daily(values)
            with np.load(SOURCE / f"{world}_{seed}.npz") as z:
                original = daily(z["values"][:1])[0]
            for arm, row in zip((*ARMS, "original"), [*m, original]):
                levels.append([seed, world, arm, *row])
            # Sum paired differences to preserve exact ties for duplicate arms.
            diff = (m[0] - m[1:]).mean(0)
            counts = (values[..., 1:] > [4, 2]).sum((1, 2))
            nh, oxygen = 8 * counts[0] - counts[1:].sum(0)
            target = (m[0, 0] <= .99 * original[0]) and np.all(m[0, 1:] <= original[1:])
            scores.append([seed, world, *diff, sum(counts[0, 0] < counts[1:, 0]),
                           sum(counts[0, 0] == counts[1:, 0]), nh < 0,
                           nh < 0 and oxygen <= 0 and diff[0] <= 0, target])
    for name, rows, columns in (
        ("geometry", geometry, "seed arm share distance pred_air pred_nh pred_do"),
        ("levels", levels, "seed world arm air nh do"),
        ("scores", scores, "seed world air_diff nh_diff do_diff beaten tied shorter joint original_target"),
    ):
        pd.DataFrame(rows, columns=columns.split()).to_csv(OUT / f"{name}.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run, range(8)))
    summarize()
