"""Bound the value of picking one complete sensor policy at 45 minutes."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e534 import schedule

bound, stages = schedule.bound, schedule.stages
PROJECT = "e537_policy_selection"
METHODS = ("fixed", "all", "stale", "water")


def evaluate(cases, branches, indices, shared):
    methods = list(indices)
    labels = [(i, i) for i in methods] if shared else list(product(methods, repeat=2))
    day = cases[0][0]
    menus = [sorted({(branches[0][i, r], branches[1][j, r]) for i, j in labels}) for r in range(len(day))]
    row = np.repeat(np.arange(len(day)), [len(menu) for menu in menus])
    arms = np.array([pair for menu in menus for pair in menu])
    effects = np.concatenate([c[4][row, arms[:, w]] for w, c in enumerate(cases)], axis=1)
    pick, value = bound.optimize(day, row, effects, False, solver_options=schedule.OPTIONS)
    if pick is None:
        return value, None
    masks = arms[pick]
    np.testing.assert_array_equal(row[pick], np.arange(len(day)))
    np.testing.assert_allclose(bound.audit([(case,) for case in cases], masks, False), value, atol=2e-7, rtol=0)
    return value, masks


def run(root, seed):
    src = root / "e536_direct_sensor_plans" / f"s{seed}"
    metrics = pd.read_csv(src / "metrics.csv")
    dest = root / PROJECT / f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    results, witness = [], []
    for stage in ("fit", "check"):
        cases, branches = [], []
        for world in bound.edit.WORLDS:
            c = bound.edit.info.read(root, seed, stage, world, masks=np.arange(16))
            day, member, code = c[:3]
            masks = np.stack([stages.read(src, f"{stage}_{world}", m, c) for m in METHODS])
            for r, action_code in enumerate(code):
                begin = 15 + 6 * ((action_code-1)//3) if action_code else 120
                for m in masks[1:, r]:
                    np.testing.assert_array_equal(c[5][m, r, :begin], c[5][masks[0, r], r, :begin])
            cases.append(c)
            branches.append(masks)
        for k in range(3):
            np.testing.assert_array_equal(cases[0][k], cases[1][k])
        vals = {}
        groups = [(name, [i], True) for i, name in enumerate(METHODS)]
        groups.extend((name, indices, shared) for name, indices in (("pair", range(2)), ("four", range(4)))
                      for shared in (True, False))
        for name, indices, shared in groups:
            val, mask = evaluate(cases, branches, indices, shared)
            water = mask is not None
            vals[name, shared] = val
            if name in METHODS:
                stored = metrics[(metrics.method == name) & (metrics.stage == stage)]
                assert len(stored) == 4 and water == stored.safe.all()
                if water:
                    np.testing.assert_allclose(val, stored.saving_pct.min(), atol=2e-7, rtol=0)
            results.append(dict(seed=seed, stage=stage, family=name, shared=shared, water=water,
                                saving=val if water else np.nan, half=val >= .5-1e-8))
            if water and name not in METHODS:
                witness.extend(dict(seed=seed, stage=stage, family=name, shared=shared, day=d, member=j,
                                    raw=a, refit=b) for d, j, (a, b) in zip(day, member, mask))
        for shared in (False, True):
            assert vals["pair", shared] + 2e-7 >= max(vals[n, True] for n in METHODS[:2])
            assert vals["four", shared] + 2e-7 >= max(vals["pair", shared], *(vals[n, True] for n in METHODS))
        for name in ("pair", "four"):
            assert vals[name, False] + 2e-7 >= vals[name, True]
    pd.DataFrame(results).to_csv(dest / "bounds.csv", index=False)
    pd.DataFrame(witness, columns=["seed","stage","family","shared","day","member","raw","refit"]).to_csv(
        dest / "witness.csv", index=False)
    print(seed, "four policy replays, common prefixes and aggregate bounds verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    args = p.parse_args()
    if args.seed is None:
        for name in ("bounds", "witness"):
            d = pd.concat([pd.read_csv(args.root / PROJECT / f"s{s}" / f"{name}.csv") for s in range(10, 15)])
            d.to_csv(HERE / f"{name}.csv", index=False)
            if name == "bounds":
                d.pivot(index=["seed","family","shared"], columns="stage", values="half").to_csv(HERE/"by_seed.csv")
    else:
        run(args.root, args.seed)
