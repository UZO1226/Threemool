"""Fit episode-level policy probabilities on the first period and score on the second."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1246"))
from controls import ARMS, SOURCE, allowed_days, daily, old

BANK = old.root / "e1246"
OUT = Path(os.getenv("E1247_OUT", old.root / "e1247"))
NAMES = ("original", *ARMS)
WORLDS = tuple(old.WORLDS)
TOL = 1e-8


def changes(levels):
    diff = levels - levels[:, :1, :]
    diff[:, :, 0] *= 100 / levels[:, :1, 0]
    return diff


def choose(diff):
    """Rows are simulators, columns are policies. Air changes are percentages."""
    size = diff.shape[1]
    feasible = (diff[:, :, 1:] <= TOL).all(axis=(0, 2))
    worst = diff[:, :, 0].max(axis=0)
    best = np.argmin(np.where(feasible, worst, np.inf))
    eye = np.eye(size)
    pure = eye[best] if worst[best] < -TOL else eye[0]
    costs = diff.transpose(0, 2, 1).reshape(-1, size)
    # Minimize a shared upper bound on the air changes in both models.
    matrix = np.column_stack((costs, np.tile([-1., 0., 0.], len(diff))))
    fit = linprog(np.r_[np.zeros(size), 1.], A_ub=matrix, b_ub=np.zeros(len(costs)),
                  A_eq=[np.r_[np.ones(size), 0.]], b_eq=[1.],
                  bounds=[(0, 1)]*size+[(None, None)], method="highs-ds",
                  options={"primal_feasibility_tolerance":1e-10,"dual_feasibility_tolerance":1e-10})
    if not fit.success:
        raise RuntimeError(fit.message)
    mix = fit.x[:-1] if fit.fun < -TOL else eye[0]
    return np.stack((pure, mix))


@torch.no_grad()
def simulate(seed):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days = allowed_days()[:16]
    _, records = old.load_development(None)
    with np.load(BANK / f"update_{seed}.npz") as z:
        steps = z["steps"]
    early = []
    for world, folder in old.WORLDS.items():
        env = old.HistoryEnv({d: records[d] for d in days}, old.fast.FastDynamics(folder / "surrogate.pkl"))
        paths = []
        for step in steps:
            agent = old.load("full", seed)
            layer = agent.pi[-1]
            vector = torch.from_numpy(step).to(layer.weight)
            layer.weight.add_(vector[:-1].reshape_as(layer.weight))
            layer.bias.add_(vector[-1])
            raw = old.rollout(env, days, agent)
            paths.append(np.stack([raw[k] for k in ("air", "nh4", "do")], axis=-1))
        with np.load(SOURCE / "review_early" / f"{world}_{seed}.npz") as ref:
            np.testing.assert_equal(paths[0], ref["values"][2])
            np.testing.assert_equal(raw["day"], ref["day"])
            np.testing.assert_equal(raw["member"], ref["member"])
            values = np.stack([ref["values"][0], *paths])
        old.put(OUT/f"early_{world}_{seed}.npz", dict(values=values, day=raw["day"], member=raw["member"], arms=NAMES))
        early.append(daily(values))
    early = np.stack(early)
    weights = choose(changes(early))
    old.put(OUT / f"selection_{seed}.npz", dict(weights=weights, levels=early, arms=NAMES, worlds=WORLDS))
    print("locked early selection", seed, flush=True)


def score():
    scores, weights = [], []
    for seed in range(8):
        with np.load(OUT/f"selection_{seed}.npz") as z:
            fit, early = z["weights"], changes(z["levels"])
        late = []
        for world in WORLDS:
            with np.load(BANK/f"{world}_{seed}.npz") as z, np.load(SOURCE/f"{world}_{seed}.npz") as ref:
                late.append(daily(np.concatenate((ref["values"][:1], z["values"]))))
        late = changes(np.stack(late))
        for source, policies in (("early", fit), ("oracle", choose(late))):
            for method, w in zip(("single", "mixed"), policies):
                weights.extend([seed, source, method, arm, prob] for arm, prob in zip(NAMES, w))
                for period, diff in (("early", early), ("late", late)):
                    outcomes = np.einsum("a,wak->wk", w, diff)
                    for world, (air, nh, do) in zip(WORLDS, outcomes):
                        scores.append([seed, source, method, period, world, -air, nh, do,
                                       -air >= 1-TOL and max(nh, do) <= TOL])
    pd.DataFrame(weights, columns="seed source method arm weight".split()).to_csv(OUT/"weights.csv", index=False)
    pd.DataFrame(scores, columns="seed source method period world saving_pct nh_diff do_diff success".split()).to_csv(OUT/"scores.csv", index=False)


if __name__ == "__main__":
    fixture = np.array([[[0.,0.,0.],[-2.,1.,-1.],[-2.,-1.,1.]]]*2)
    np.testing.assert_allclose(choose(fixture), [[1.,0.,0.],[0.,.5,.5]])
    OUT.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(simulate, range(8)))
    score()
