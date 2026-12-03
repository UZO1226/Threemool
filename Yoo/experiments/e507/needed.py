"""Count necessary baseline holds and above-baseline deliveries at the third high command."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e505"))
import capacity

info = capacity.info
MODES = ("nominal", "distinct", "hold", "increase")


def event_codes(case, row, mask, actions):
    third = np.array([int(m).bit_count() == 3 for m in mask]) & (case[2][row] > 0)
    result = np.zeros((len(row), 4), bool)
    result[:, 0] = third
    last = np.array([int(m).bit_length()-1 for m in mask[third]])
    prefix = mask[third] ^ (1 << last)
    node = (1 << last)-1+prefix
    r = row[third]
    low, high, _, _, base = actions[node, r].T
    result[third, 1] = high > low
    result[third, 2] = (high > low) & (base == high)
    result[third, 3] = high > base
    np.testing.assert_array_equal(result[:, 1], result[:, 2] | result[:, 3])
    t = 14+6*((case[2][r]-1)//3)+last
    np.testing.assert_array_equal(case[5][mask[third], r, t, 0], high)
    np.testing.assert_array_equal(case[5][prefix, r, t, 0], low)
    return result


def run(root, seed, stage):
    cases, actions, options = [], [], []
    for world in capacity.WORLDS:
        case = info.read(root, seed, stage, world, masks=np.arange(16))
        with np.load(root / "e496_cross_policy_costs" / f"s{seed}" / f"{stage}_{world}_close.npz") as f:
            np.testing.assert_array_equal(f["day"], case[0])
            np.testing.assert_array_equal(f["member"], case[1])
            options.append(capacity.menus(f["mask"], 3))
        with np.load(root / "e416_four_flow_choices" / f"s{seed}" / f"{stage}_{world}.npz") as f:
            actions.append(f["actions"])
        cases.append(case)
    day, member = cases[0][:2]
    for a, b in zip(cases[0][:3], cases[1][:3]):
        np.testing.assert_array_equal(a, b)
    row, directive = [], []
    for r in range(len(day)):
        _, idx = np.unique(np.stack([v[r] for v in options], axis=1), axis=0, return_index=True)
        row.extend([r]*len(idx))
        directive.extend(idx)
    row, directive = np.array(row), np.array(directive)
    masks = [v[row, directive] for v in options]
    effect = np.concatenate([c[4][row, m] for c, m in zip(cases, masks)], axis=1)
    per_world = np.array([event_codes(c, row, m, a) for c, m, a in zip(cases, masks, actions)])
    events = per_world.any(axis=0)
    dates = np.unique(day)
    one = (np.arange(len(day))[:, None] == row)
    constraints = [LinearConstraint(csr_matrix(one), 1, 1),
                   LinearConstraint(csr_matrix(effect.reshape(len(row), -1).T), -np.inf, np.tile(info.LIMIT, 4))]
    water = effect[..., 1:].reshape(len(row), -1).T*len(dates)
    for d in dates:
        constraints.append(LinearConstraint(csr_matrix(water*(day[row] == d)), -np.inf,
                                            np.tile(info.LIMIT[1:], 4)))
    reference = pd.read_csv(HERE.parent / "e505" / "bounds.csv").query(
        "seed==@seed and stage==@stage").set_index("cap")
    records, witness = [], []
    for j, mode in enumerate(MODES):
        result = milp(events[:, j].astype(float), integrality=np.ones(len(row)), bounds=Bounds(0, 1),
                      constraints=constraints, options={"mip_rel_gap": 0.})
        tag = dict(seed=seed, stage=stage, mode=mode)
        if result.status == 2:
            assert reference.loc[3, "minimum"] != 0
            records.append(dict(**tag, feasible=False, pairs=None))
            continue
        assert result.success and reference.loc[3, "minimum"] == 0, result.message
        chosen = np.flatnonzero(np.rint(result.x))
        np.testing.assert_array_equal(row[chosen], np.arange(len(day)))
        optimum = int(events[chosen, j].sum())
        assert abs(result.fun-optimum) < 1e-7 and abs(result.mip_dual_bound-optimum) < 1e-7
        assert reference.loc[2, "minimum"] != 0 or optimum == 0
        records.append(dict(**tag, feasible=True, pairs=optimum))
        for wi, (case, m) in enumerate(zip(cases, masks)):
            trace = case[5][m[chosen], np.arange(len(day))]
            for ei, end in enumerate((95, 120)):
                a, b = [info.assign.raw.measures(v[:, :end]) for v in (trace, case[6])]
                diff = a-b
                avg = diff.mean(0)
                avg[0] *= 100/b[:, 0].mean()
                np.testing.assert_allclose(avg, effect[chosen, wi*2+ei].sum(0), rtol=0, atol=1e-8)
                assert (avg <= info.LIMIT+1e-8).all()
                for d in dates:
                    assert (diff[day == d, 1:].mean(0) <= info.LIMIT[1:]+1e-8).all()
            for r, i in enumerate(chosen):
                witness.append(dict(**tag, day=day[r], member=member[r], world=capacity.WORLDS[wi],
                                    directive=directive[i], mask=m[i], **dict(zip(MODES, per_world[wi, i]))))
    if records[0]["feasible"]:
        distinct = records[1]["pairs"]
        assert max(records[2]["pairs"], records[3]["pairs"]) <= distinct <= records[0]["pairs"]
    print(seed, stage, [r["pairs"] for r in records], flush=True)
    return records, witness


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    records, witness = [], []
    for seed in ([12] if args.pilot else range(10, 15)):
        for stage in (("check",) if args.pilot else ("fit", "check")):
            a, b = run(args.root, seed, stage)
            records.extend(a)
            witness.extend(b)
    if not args.pilot:
        pd.DataFrame(records).to_csv(HERE / "bounds.csv", index=False)
        pd.DataFrame(witness).to_csv(HERE / "witness.csv", index=False)
