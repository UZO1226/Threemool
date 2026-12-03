"""Find whether the two revisable slots can be shared across members or set in advance."""
import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e510"))
import edit

PAIRS = tuple(combinations((1, 2, 3), 2))
NAMES = ("45_60", "45_75", "60_75")
LIMIT = edit.info.LIMIT


def calculate(cases, plans, units, pair_tables, mode, all_dates):
    day = cases[0][0]
    dates, di = np.unique(day, return_inverse=True)
    n_dates = len(dates)
    rows, masks, membership = [], [], []
    for r in range(len(day)):
        groups = [set(zip(*(pair_tables[i][k][r] for i in units))) for k in range(len(PAIRS))]
        union = set.union(*groups)
        assert union == set(zip(*(plans[i][r] for i in units)))
        candidates = groups[NAMES.index(mode)] if mode in NAMES else union
        for pair in sorted(candidates):
            rows.append(r)
            masks.append(pair)
            membership.append([pair in g for g in groups])
    rows = np.array(rows)
    masks = np.array(masks)
    membership = np.array(membership)
    k = len(rows)
    effect = np.concatenate([cases[i][4][rows, masks[:, wi]] for wi, i in enumerate(units)], axis=1)
    share = mode == "date"
    extra = 3*n_dates if share else 0
    def padded(a):
        return csr_matrix(np.pad(a, ((0, 0), (0, extra))))
    constraints = [LinearConstraint(padded(np.arange(len(day))[:, None] == rows), 1, 1),
                   LinearConstraint(padded(effect.reshape(k,-1).T), -np.inf, np.tile(LIMIT, 2*len(units)))]
    if all_dates:
        water = effect[..., 1:].reshape(k,-1).T*n_dates
        for i in range(n_dates):
            constraints.append(LinearConstraint(padded(water*(di[rows] == i)), -np.inf,
                                                np.tile(LIMIT[1:], 2*len(units))))
    if share:
        select_pair = np.zeros((n_dates, k+extra))
        select_pair[:, k:] = np.repeat(np.eye(n_dates), 3, axis=1)
        constraints.append(LinearConstraint(csr_matrix(select_pair), 1, 1))
        # Each row uses exactly one option, so choosing pair j excludes all incompatible options.
        matrix = np.zeros((len(day)*3, k+extra))
        for r in range(len(day)):
            for j in range(3):
                matrix[3*r+j, :k] = (rows == r) & ~membership[:, j]
                matrix[3*r+j, k+3*di[r]+j] = 1
        constraints.append(LinearConstraint(csr_matrix(matrix), -np.inf, 1))
    result = milp(np.zeros(k+extra), integrality=np.ones(k+extra), bounds=Bounds(0, 1),
                  constraints=constraints, options={"mip_rel_gap": 0.})
    if result.status == 2:
        return None
    assert result.success, result.message
    chosen = np.flatnonzero(np.rint(result.x[:k]))
    np.testing.assert_array_equal(rows[chosen], np.arange(len(day)))
    if share:
        y = np.rint(result.x[k:]).reshape(n_dates, 3)
        np.testing.assert_array_equal(y.sum(1), 1)
        group = y.argmax(1)[di]
    elif mode in NAMES:
        group = np.full(len(day), NAMES.index(mode), int)
    else:
        group = membership[chosen].argmax(1)
    assert membership[chosen, group].all()
    return masks[chosen], group


def run(root, seed, stage):
    cases, parent, plans, pair_tables = [], [], [], []
    for world in edit.WORLDS:
        c = edit.info.read(root, seed, stage, world, masks=np.arange(16))
        with np.load(root/"e500_replan_after_first_delivery"/f"s{seed}"/f"{stage}_{world}_observed.npz") as f:
            p = f["mask"]
            np.testing.assert_array_equal(f["day"], c[0])
            np.testing.assert_array_equal(f["member"], c[1])
            np.testing.assert_array_equal(f["trace"], c[5][p, np.arange(len(p))])
        cases.append(c)
        parent.append(p)
        plans.append(edit.tables(p)["two"])
        pair_tables.append([edit.tables(p, slots)["two"] for slots in PAIRS])
    for a,b in zip(cases[0][:3], cases[1][:3]):
        np.testing.assert_array_equal(a,b)
    ref = pd.read_csv(HERE.parent/"e510"/"bounds.csv").query(
        "seed==@seed and stage==@stage and mode=='two'").set_index("scope")
    day, member, code = cases[0][:3]
    rows = np.arange(len(day))
    bounds, witness, flags = [], [], {}
    for mode in (*NAMES, "date", "member"):
        scopes = (("paired", (0,1)), ("raw", (0,)), ("refit", (1,))) if mode != "date" else (("paired",(0,1)),)
        for scope, units in scopes:
            tag = dict(seed=seed, stage=stage, mode=mode, scope=scope)
            solution = calculate(cases, plans, units, pair_tables, mode, True)
            daily = solution is not None
            if not daily:
                solution = calculate(cases, plans, units, pair_tables, mode, False)
            period = solution is not None
            bounds.append(dict(**tag, period=period, all_dates=daily))
            flags[mode, scope] = np.array([period, daily])
            if mode == "member":
                np.testing.assert_array_equal(flags[mode,scope], ref.loc[scope, ["period","all_dates"]].to_numpy(bool))
            if not period:
                continue
            masks, group = solution
            water_safe = True
            for wi, idx in enumerate(units):
                c = cases[idx]
                picked = masks[:,wi]
                trace = c[5][picked,rows]
                for r in rows:
                    available = PAIRS[group[r]]
                    changed = int(picked[r] ^ parent[idx][r])
                    assert changed & ~sum(1 << t for t in available) == 0
                    t = (14+6*((code[r]-1)//3)+min(available)) if code[r] else 120
                    np.testing.assert_array_equal(trace[r,:t], c[5][parent[idx][r],r,:t])
                    witness.append(dict(**tag, world=edit.WORLDS[idx], day=day[r], member=member[r],
                                        pair=NAMES[group[r]], original=parent[idx][r], mask=picked[r]))
                for ei,end in enumerate((95,120)):
                    a,b = [edit.info.assign.raw.measures(v[:,:end]) for v in (trace,c[6])]
                    diff = a-b
                    avg = diff.mean(0)
                    avg[0] *= 100/b[:,0].mean()
                    np.testing.assert_allclose(avg, c[4][rows,picked,ei].sum(0), atol=1e-8,rtol=0)
                    assert (avg <= LIMIT+1e-8).all()
                    for d in np.unique(day):
                        water_safe &= (diff[day == d,1:].mean(0) <= LIMIT[1:]+1e-9).all()
            assert daily == water_safe
    for mode in NAMES:
        assert (flags[mode,"paired"] <= flags[mode,"raw"]).all() and (flags[mode,"paired"] <= flags[mode,"refit"]).all()
        assert (flags[mode,"paired"] <= flags["date","paired"]).all()
    assert (flags["date","paired"] <= flags["member","paired"]).all()
    print(seed, stage, {m:flags[m,"paired"].tolist() for m in (*NAMES,"date","member")}, flush=True)
    return bounds,witness


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    bounds,witness = [],[]
    for seed in ([12] if a.pilot else range(10,15)):
        for stage in (("check",) if a.pilot else ("fit","check")):
            b,w = run(a.root,seed,stage)
            bounds.extend(b)
            witness.extend(w)
    if not a.pilot:
        pd.DataFrame(bounds).to_csv(HERE/"bounds.csv",index=False)
        pd.DataFrame(witness).to_csv(HERE/"witness.csv",index=False)
