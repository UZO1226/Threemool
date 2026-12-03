"""Choose a guarded feedback program by minimizing air within a period water budget."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e586 import allocate

PROJECT = "e587_quality_first_allocation"
METHODS = ("joint", "current", "period")
AIR = np.arange(16)%4 == 0
ORDER = np.count_nonzero(allocate.past.control.PROGRAMS, axis=1)


def rank(water, air, local):
    return int(np.lexsort((np.arange(len(water)), ORDER, local.round(8), air.round(8), water.round(8)))[0])


def period(current, proxies):
    n, k, width = proxies.shape
    flat = proxies.reshape(n*k, width).T
    equality = np.column_stack((np.repeat(np.eye(n), k, axis=1), np.zeros(n)))
    obj = np.r_[np.zeros(n*k), 1.]
    water = flat[~AIR]
    air = flat[AIR]
    matrix1 = np.column_stack((water, -np.ones(len(water))))
    matrix2 = np.vstack((np.column_stack((water, np.zeros(len(water)))), np.column_stack((air, -np.ones(len(air))))))
    def solve(matrix, rhs, lower):
        res = linprog(obj, A_ub=matrix, b_ub=rhs, A_eq=equality, b_eq=np.ones(n),
                      bounds=[(0., 1.)]*(n*k)+[(lower, None)], method="highs",
                      options={"primal_feasibility_tolerance":1e-9, "dual_feasibility_tolerance":1e-9})
        assert res.success, res.message
        return res.x[:-1], float(res.fun)
    unique, inv = np.unique(current, axis=0, return_inverse=True)
    levels = []
    for plan in unique:
        mix, slack = solve(matrix1, -plan[~AIR], 0.)
        np.testing.assert_allclose(slack, max(0., (water@mix+plan[~AIR]).max()), atol=2e-7, rtol=0)
        levels.append(slack)
    cap = min(levels)
    # Tolerances are in summed normalized costs before the identical date denominator.
    allowed = np.array(levels) <= cap+1e-8
    air_cost = np.full(len(unique), np.inf)
    for i in np.flatnonzero(allowed):
        p = unique[i]
        mix, worst = solve(matrix2, np.r_[cap+2e-8-p[~AIR], -p[AIR]], None)
        assert (water@mix+p[~AIR]).max() <= cap+3e-7
        np.testing.assert_allclose(worst, (air@mix+p[AIR]).max(), atol=2e-7, rtol=0)
        air_cost[i] = worst/(n+1)
    picked = rank((~allowed[inv]).astype(float), air_cost[inv], current[:, AIR].max(1))
    return picked, cap/(n+1), air_cost[inv[picked]], int(allowed[inv].sum())


def run(root, seed, pilot):
    costs, ghosts, details = [], [], []
    def choose(now, proxy):
        local = now[:, AIR].max(1)
        joint = allocate.forced_values(now, proxy)
        a = rank(np.zeros(27), joint, local)
        b = rank(np.maximum(0.,now[:, ~AIR].max(1)), local, local)
        c, slack, air, count = period(now, proxy)
        costs.append(now)
        padded = np.full((5,*now.shape), np.nan)
        padded[:len(proxy)] = proxy
        ghosts.append(padded)
        details.append((slack, air, count))
        return dict(zip(METHODS, (a,b,c)))
    allocate.run(root, seed, pilot, chooser=choose, methods=METHODS, project=PROJECT, primary="period")
    if pilot:
        return
    dest = root/PROJECT/f"s{seed}"
    frame = pd.read_csv(dest/"decisions.csv")
    ref = pd.read_csv(allocate.HERE/"decisions.csv").query("seed==@seed")
    keys = ["seed","stage","world","day","member"]
    np.testing.assert_array_equal(frame.set_index(keys).joint, ref.set_index(keys).loc[frame.set_index(keys).index, "allocated"])
    frame[["slack","air_bound","tied_rules"]] = np.array(details)
    frame.to_csv(dest/"decisions.csv", index=False)
    np.savez_compressed(dest/"forecasts.npz", current=np.stack(costs), proxy=np.stack(ghosts),
                        day=frame.day.to_numpy(str), member=frame.member, stage=frame.stage.to_numpy(str), world=frame.world.to_numpy(str))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    c = np.zeros((27,16))
    c[0,AIR], c[1,AIR], c[2:,AIR] = -4., -1., 5.
    c[0,~AIR] = 1.
    pick, cap, air, n = period(c, np.zeros((1,27,16)))
    assert pick == 1 and cap == 0 and abs(air+.5)<1e-7 and n==26
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("metrics","decisions"):
            pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv", float_precision="round_trip") for s in range(10,15)]).to_csv(HERE/f"{name}.csv",index=False)
