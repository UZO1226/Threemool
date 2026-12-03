"""Test which paths can share one schedule while meeting the operational constraints."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e466"))
import assign

MASKS = np.array([m for m in range(16) if m.bit_count() <= 2])
LIMIT = np.array([-.5, 0., 0., .05])
METHODS = ("day", "observed", "shift1", "shift2", "shift3", "shift4", "member")


def read(root, seed, stage, world, masks=MASKS):
    name = f"{stage}_{world}.npz"
    with np.load(root / "e416_four_flow_choices" / f"s{seed}" / name) as br, np.load(
            root / "e325_overnight" / f"s{seed}" / stage / world / "neutral.npz") as off:
        day, member, code = (br[k] for k in ("day", "member", "code"))
        np.testing.assert_array_equal(day, off["day"])
        np.testing.assert_array_equal(member, off["member"])
        low, high, _, _, base = br["actions"][0].T
        active = code > 0
        assert ((base[active] == low[active]) | (base[active] == high[active])).all()
        sign = (high > base).astype(int) - (low < base).astype(int)
        paths = br["paths"][masks]
        neutral = np.stack([off[k] for k in ("air", "nh4", "max_do")], axis=-1)
        contributions = []
        for end in (95, 120):
            ref = assign.raw.measures(neutral[:, :end])
            delta = assign.raw.measures(paths[:, :, :end]) - ref
            delta[..., 0] *= 100 / ref[:, 0].mean()
            contributions.append(delta.transpose(1, 0, 2) / len(day))
        return day, member, code, sign, np.stack(contributions, axis=2), paths, neutral


def labels(day, member, signs, method):
    result = np.zeros_like(signs)
    if method == "member":
        result[:] = member
    elif method != "day":
        shift = int(method[-1]) if method.startswith("shift") else 0
        for d in np.unique(day):
            group = np.flatnonzero(day == d)
            group = group[np.argsort(member[group])]
            np.testing.assert_array_equal(member[group], np.arange(5))
            result[:, group] = signs[:, np.roll(group, shift)]
            # Preserve the paired raw/refit labels within this date.
            np.testing.assert_array_equal(sorted(map(tuple, result[:, group].T)),
                                          sorted(map(tuple, signs[:, group].T)))
    pair = np.column_stack((np.tile(day, len(signs)), result.ravel().astype(str)))
    _, ids = np.unique(pair, axis=0, return_inverse=True)
    return ids.reshape(signs.shape)


def feasible(group_cost, water_only):
    # Binary variables for alternatives to mask zero. At most one per group.
    n, k, _, _ = group_cost.shape
    included = slice(1, None) if water_only else slice(None)
    zero = group_cost[:, 0, :, included].sum(0)
    upper = (LIMIT[included] - zero).ravel()
    if (upper >= -1e-10).all():
        return np.zeros(n, int)
    if k == 1:
        return None
    delta = (group_cost[:, 1:] - group_cost[:, :1])[:, :, :, included].reshape(n * (k - 1), -1)
    one = np.repeat(np.eye(n), k - 1, axis=1)
    result = milp(np.zeros(len(delta)), bounds=Bounds(0, 1), integrality=np.ones(len(delta)),
                  constraints=[LinearConstraint(one, -np.inf, 1), LinearConstraint(delta.T, -np.inf, upper)],
                  options={"mip_rel_gap": 0.})
    if result.status == 2:
        # Cross-check infeasibility with every schedule represented explicitly.
        full = group_cost[:, :, :, included].reshape(n*k, -1).T
        bound = np.tile(LIMIT[included], group_cost.shape[2])
        select_one = np.repeat(np.eye(n), k, axis=1)
        objective = np.zeros(n*k)
        check = linprog(objective, A_ub=full, b_ub=bound, A_eq=select_one,
                        b_eq=np.ones(n), bounds=(0, 1), method="highs")
        if check.success:
            check = milp(objective, bounds=Bounds(0, 1), integrality=np.ones(n*k),
                         constraints=[LinearConstraint(select_one, 1, 1),
                                      LinearConstraint(full, -np.inf, bound)])
        assert check.status == 2, check.message
        return None
    assert result.success, result.message
    flag = np.rint(result.x).astype(int).reshape(n, k - 1)
    assert (flag.sum(1) <= 1).all()
    return flag @ np.arange(1, k)


def run(root, smoke):
    previous = pd.read_csv(HERE.parent / "e417" / "witness.csv").query("k==2 and group=='paired'")
    records, measured, witnesses = [], [], []
    for seed in ([10] if smoke else range(10,15)):
        for stage in assign.STAGES:
            cases = [read(root, seed, stage, w) for w in assign.WORLDS]
            day, member, code = cases[0][:3]
            for i in range(3):
                np.testing.assert_array_equal(cases[1][i], cases[0][i])
            assert all(np.unique(code[day == d]).size == 1 for d in np.unique(day))
            signs = np.stack([c[3] for c in cases])
            outcomes = {}
            for method in METHODS:
                ids = labels(day, member, signs, method)
                ng = int(ids.max()) + 1
                group_cost = np.zeros((ng, len(MASKS), 4, 4))
                for wi, c in enumerate(cases):
                    np.add.at(group_cost[:, :, 2*wi:2*wi+2], ids[wi], c[4])
                if method == "member":
                    # Reuse the existing certified solution to the less restrictive problem.
                    choice = np.zeros(ng, int)
                    saved = previous.query("seed==@seed and stage==@stage")
                    for row in saved.itertuples():
                        i, = np.flatnonzero((day == row.day) & (member == row.member))
                        choice[ids[assign.WORLDS.index(row.world), i]] = np.flatnonzero(MASKS == row.mask)[0]
                else:
                    choice = feasible(group_cost, False)
                passed = choice is not None
                if not passed:
                    choice = feasible(group_cost, True)
                safe = choice is not None
                ctx = dict(seed=seed, stage=stage, method=method)
                records.append(dict(**ctx, groups=ng, safe=safe, passed=passed))
                outcomes[method] = passed
                if not safe:
                    continue
                aggregate = group_cost[np.arange(ng), choice].sum(0)
                assert (aggregate[:, 1:] <= LIMIT[1:] + 1e-8).all()
                assert passed == (aggregate[:, 0] <= LIMIT[0] + 1e-8).all()
                for wi, (world, c) in enumerate(zip(assign.WORLDS, cases)):
                    paths, neutral = c[5:]
                    selected = choice[ids[wi]]
                    trace = paths[selected, np.arange(len(day))]
                    for i, m in enumerate(MASKS[selected]):
                        witnesses.append(dict(**ctx, world=world, day=day[i], member=member[i],
                                              group_id=ids[wi,i], mask=m))
                    for ei, end in enumerate((95, 120)):
                        ref = assign.raw.measures(neutral[:, :end]).mean(0)
                        diff = assign.raw.measures(trace[:, :end]).mean(0) - ref
                        pct = -100 * diff[0]/ref[0]
                        np.testing.assert_allclose(aggregate[2*wi+ei], [-pct, *diff[1:]], rtol=0, atol=1e-8)
                        measured.append(dict(**ctx, world=world, end=end, **dict(zip(assign.VALUES, (pct, *diff)))))
            assert outcomes["member"] and (not outcomes["day"] or all(outcomes.values()))
            print(seed, stage, "validated grouped decisions", flush=True)
    if smoke:
        return
    pd.DataFrame(records).to_csv(HERE / "bounds.csv", index=False)
    pd.DataFrame(measured).to_csv(HERE / "metrics.csv", index=False)
    pd.DataFrame(witnesses).to_csv(HERE / "witness.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.root, a.smoke)
