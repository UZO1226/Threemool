"""Compute the constrained aeration frontier for shared daily feedback programs."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e519 import bound
from e534.schedule import OPTIONS
from e570 import authority

PROJECT = "e572_shared_daily_program"


def load_run(root, seed, stage, world):
    folder = f"s{seed}"
    key = f"{stage}_{world}.npz"
    with np.load(root/authority.PROJECT/folder/key) as f:
        days, members, menus = (f[k] for k in ("day", "member", "routes"))
    with np.load(root/"e416_four_flow_choices"/folder/key) as f:
        paths = f["paths"]
        for col, values in (("day", days), ("member", members)):
            np.testing.assert_array_equal(f[col], values)
    with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
        neutral = np.stack([f[k] for k in ("air", "nh4", "max_do")], axis=2)
        np.testing.assert_array_equal(f["day"], days)
        np.testing.assert_array_equal(f["member"], members)
    rr = np.arange(len(days))
    effects = []
    for end in (95, 120):
        off = authority.budget.physical(neutral[:, :end])
        delta = authority.budget.physical(paths[:, :, :end])[menus, rr] - off
        delta[..., 0] *= 100/off[:, 0].mean()
        effects.append(delta / len(days))
    return days, members, menus, paths, neutral, np.stack(effects, axis=2)


def solve(effects, group):
    units, index = np.unique(group, return_inverse=True)
    menu = np.stack([effects[:, index == i].sum(1) for i in range(len(units))])
    # Preserve a valid original program label when multiple actions reproduce a path.
    pieces, programs, rows = [], [], []
    for i, values in enumerate(menu):
        _, first = np.unique(values.reshape(len(values), -1), axis=0, return_index=True)
        labels = np.sort(first)
        pieces.extend(values[labels])
        programs.extend(labels)
        rows.extend([i]*len(labels))
    picked, saving = bound.optimize(units, np.array(rows), np.array(pieces), False, solver_options=OPTIONS)
    if picked is None:
        return saving, None
    return saving, np.array(programs)[picked][index]


def run(root, seed):
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    ref_metrics = pd.read_csv(authority.HERE/"metrics.csv").query("seed==@seed")
    ref_bounds = pd.read_csv(authority.HERE/"bounds.csv").query("seed==@seed and group=='all' and scope=='shared'")
    results, witness, metrics = [], [], []
    for stage in ("fit", "check"):
        data = [load_run(root, seed, stage, world) for world in authority.dose.pi.WORLDS]
        days, members = data[0][:2]
        for case in data:
            np.testing.assert_array_equal(case[0], days)
            np.testing.assert_array_equal(case[1], members)
        effects = np.concatenate([case[-1] for case in data], axis=2)
        totals = effects.sum(1)
        feasible = (totals[:, :, 1:] <= bound.LIMIT[1:]+1e-9).all(axis=(1, 2))
        fixed = max((-totals[p, :, 0].max() for p in np.flatnonzero(feasible)), default=-np.inf)
        ref = ref_metrics.query("stage==@stage").groupby("program")
        np.testing.assert_array_equal(feasible, ref.water.all())
        np.testing.assert_allclose(-totals[:, :, 0].max(1), ref.saving.min(), atol=1e-8)
        val, ids = solve(effects, days)
        item = ref_bounds.query("stage==@stage").iloc[0]
        upper = item.saving if item.water else -np.inf
        assert fixed <= val+2e-7 and val <= upper+2e-7
        for scope, score in (("uniform", fixed), ("day", val), ("member", upper)):
            results.append(dict(seed=seed, stage=stage, scope=scope, water=np.isfinite(score),
                                saving=score if np.isfinite(score) else np.nan, half=score >= .5-1e-8))
        if ids is not None:
            for day in np.unique(days):
                labels = np.unique(ids[days == day])
                assert len(labels) == 1
                witness.append(dict(seed=seed, stage=stage, day=day, program=labels[0]))
            audited = []
            for world, (_, _, menus, paths, neutral, _) in zip(authority.dose.pi.WORLDS, data):
                rr = np.arange(len(days))
                trace = paths[menus[ids, rr], rr]
                audited.extend(authority.budget.measures(trace, neutral, dict(seed=seed, stage=stage, world=world)))
            np.testing.assert_allclose(min(m["saving"] for m in audited), val, rtol=0, atol=2e-7)
            assert all(m["water"] for m in audited)
            metrics.extend(audited)
        print(seed, stage, fixed, val, upper, flush=True)
    for name, records, columns in (("bounds", results, list(results[0])),
                                   ("witness", witness, ["seed","stage","day","program"]),
                                   ("metrics", metrics, ["seed","stage","world","end","saving","water","half","air","nh","do","mean_nh"])):
        pd.DataFrame(records, columns=columns).to_csv(dest/f"{name}.csv", index=False)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    args = p.parse_args()
    if args.seed is not None:
        run(args.root, args.seed)
    else:
        for name in ("bounds", "witness", "metrics"):
            frames = [pd.read_csv(args.root/PROJECT/f"s{i}"/f"{name}.csv") for i in range(10, 15)]
            pd.concat([f for f in frames if len(f)]).to_csv(HERE/f"{name}.csv", index=False)
