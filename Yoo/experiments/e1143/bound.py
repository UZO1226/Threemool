"""Find attainable joint quality gains for the two registered information sets."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from schedules import BITS, HERE, RAW, ROOT, SCHEDULES, replay

TABLES = Path(os.getenv("E1143_TABLES", HERE))
LIMIT = np.array([.05, 1860/432, 720/432])
METRICS = ["air_pct", "nh", "nh_minutes", "do_minutes"]


def solve(delta, budget, reference, name):
    # Each group chooses probabilities summing to one. Outcomes in delta are
    # changes from that episode's neutral path, in the units of the report.
    groups, schedules, _ = delta.shape
    cols = groups*schedules
    v = delta.reshape(-1, 4).T / groups
    sums = sparse.kron(sparse.eye(groups), np.ones((1, schedules)), format="csr")
    eq = sparse.block_diag([sums, np.zeros((0, 1))], format="csr")
    eq = sparse.vstack((eq, sparse.csr_matrix(np.r_[v[0], 0][None, :])), format="csr")
    target = np.r_[np.ones(groups), budget]
    cap = np.minimum(LIMIT, [np.inf, np.inf, reference[3]])
    rhs = np.r_[cap, reference[1:3]]
    ub = sparse.csr_matrix(np.column_stack((v[[1, 2, 3, 1, 2]], [0, 0, 0, *LIMIT[:2]])))
    objective = np.r_[np.zeros(cols), -1.]
    result = linprog(objective, A_ub=ub, b_ub=rhs, A_eq=eq, b_eq=target,
                     bounds=[(0, None)]*cols + [(None, None)], method="highs")
    row = dict(scope=name, budget=budget, status=result.message, supported=False)
    if result.status == 2:
        return row
    if not result.success:
        raise RuntimeError(result.message)
    prob = result.x[:-1].reshape(groups, schedules)
    actual = np.einsum("ij,ijk->k", prob, delta)/groups
    gain = reference[1:3]-actual[1:3]
    t = min(gain/LIMIT[:2])
    np.testing.assert_allclose(prob.sum(1), 1, atol=1e-7, rtol=0)
    np.testing.assert_allclose(actual[0], budget, atol=1e-7, rtol=0)
    np.testing.assert_allclose(t, -result.fun, atol=1e-6, rtol=0)
    assert np.all(actual[1:] <= cap+1e-7) and np.min(prob) >= -1e-8
    dual = target @ result.eqlin.marginals + rhs @ result.ineqlin.marginals
    np.testing.assert_allclose(dual, result.fun, atol=1e-6, rtol=0)
    idx = np.flatnonzero(prob)
    np.savez_compressed(RAW/f"witness_{name}_{budget}.npz", shape=prob.shape, index=idx,
                        weight=prob.ravel()[idx], equality=result.eqlin.marginals,
                        inequality=result.ineqlin.marginals)
    row.update(dict(zip(METRICS, actual)), t=t, gain_nh=gain[0], gain_minutes=gain[1],
               supported=bool(t>1e-6), dual_t=-dual)
    return row


def main():
    panels = []
    for fit in replay.prev.SEEDS:
        with np.load(RAW/f"fit_{fit}.npz") as z:
            arr = z["metrics"]
            assert arr.shape == (64, 405, 4) and np.isfinite(arr).all()
            np.testing.assert_array_equal(z["schedules"], SCHEDULES)
            if panels:
                np.testing.assert_array_equal(z["day"], days)
            days = z["day"]
            panels.append(arr.reshape(64, 81, 5, 4))
    all_paths = np.stack(panels)  # fit, schedule, day, member, metric
    neutral = all_paths[:, 0]
    folds = []
    for i, ids in enumerate(np.array_split(np.arange(len(days)), 3)):
        baseline = neutral[:, ids, :, :].mean((0, 1, 2))
        lower = all_paths.min(1)[:, ids, :, 2].mean()
        folds.append(dict(fold=i+1, start=days[ids[0]], end=days[ids[-1]], days=len(ids),
                          neutral_nh_minutes=baseline[2], neutral_do_minutes=baseline[3],
                          unrestricted_min_nh_minutes=lower, removable_minutes=baseline[2]-lower))
    TABLES.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(folds).to_csv(TABLES/"folds.csv", index=False)
    d = all_paths-neutral[:, None]
    d[..., 0] *= -100/neutral[..., 0].mean()
    episodes = d.transpose(0, 2, 3, 1, 4).reshape(-1, 64, 4)
    refs = pd.read_csv(HERE.parent/"e1139/matched.csv").query("period=='train' and arm=='N'")
    rows = []
    for budget in (1., 1.5):
        ref = refs[refs.budget==budget].set_index("metric").loc[METRICS,"point"].to_numpy()
        for name, choices in [("common", episodes.mean(0, keepdims=True)), ("clairvoyant", episodes)]:
            row = solve(choices, budget, ref, name)
            rows.append(row)
            print(row, flush=True)
    pd.DataFrame(rows).to_csv(TABLES/"bounds.csv", index=False)
    verdict = {scope:all(r["supported"] for r in rows if r["scope"]==scope)
               for scope in ("common", "clairvoyant")}
    (TABLES/"verdict.json").write_text(json.dumps(verdict, indent=2)+"\n")


if __name__ == "__main__":
    main()
