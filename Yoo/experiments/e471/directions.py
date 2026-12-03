"""Audit fixed sequences of PI direction permissions through realized guarded flows."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e466"))
import assign

GRID = np.array(list(product(range(4), repeat=4)))
NAMES = ("cut", "raise", "off", "both")
COUNTS = np.array([k.bit_count() for k in range(16)])
SUBSETS = {"eleven": (GRID < 2).all(1) & ((GRID == 1).sum(1) <= 2),
           "low_high": (GRID < 2).all(1), "direction": np.ones(len(GRID), bool)}


def route(actions, cap):
    n = actions.shape[1]
    rows = np.arange(n)
    mask = np.zeros((len(GRID), n), int)
    for slot in range(4):
        bit = 1 << slot
        low, high, _, _, base = actions[bit - 1 + mask, rows].transpose(2, 0, 1)
        mode = GRID[:, slot, None]
        higher = (mode == 1) | ((mode == 2) & (base == high)) | ((mode == 3) & (base == low))
        mask += bit * (higher & (high > low) & (COUNTS[mask] < cap))
    # Independent check of which requested flow each terminal path would have received.
    for leaf in np.flatnonzero(COUNTS <= cap):
        match = np.ones(mask.shape, bool)
        for slot in range(4):
            bit = 1 << slot
            prefix = leaf % bit
            low, high, _, _, base = actions[bit - 1 + prefix].T
            pi_flow = np.where(base == high, low, high)
            desired = np.stack((low, high, base, pi_flow))[GRID[:, slot]]
            high_chosen = (desired > low) & (COUNTS[prefix] < cap)
            match &= high_chosen == bool(leaf & bit)
        np.testing.assert_array_equal(match, mask == leaf)
    return mask


def evaluate(root, seed, stage, baseline):
    physical = {}
    for world in assign.WORLDS:
        name = f"{stage}_{world}.npz"
        with np.load(root / "e416_four_flow_choices" / f"s{seed}" / name) as br, np.load(
                root / "e325_overnight" / f"s{seed}" / stage / world / "neutral.npz") as off:
            for k in ("day", "member"):
                np.testing.assert_array_equal(br[k], off[k])
            paths = br["paths"]
            reference = np.stack([off[k] for k in ("air", "nh4", "max_do")], axis=-1)
            rows = np.arange(len(reference))
            by_cap = {cap: route(br["actions"], cap) for cap in (2, 4)}
            for end in (95, 120):
                cost = assign.raw.measures(paths[:, :, :end])
                neutral = assign.raw.measures(reference[:, :end]).mean(0)
                for cap, mask in by_cap.items():
                    diff = cost[mask, rows].mean(1) - neutral
                    saving = -100 * diff[:, 0] / neutral[0]
                    physical[world, end, cap] = np.column_stack((saving, diff[:, 1:]))
                    if cap == 4:
                        for i in (0, 2, 3):
                            index, = np.flatnonzero((GRID == i).all(1))
                            old = baseline.loc[seed, stage, world, NAMES[i], end]
                            np.testing.assert_allclose([saving[index], *diff[index]], old[list(assign.VALUES)].to_numpy(float),
                                                       atol=1e-8, rtol=0)
    return {cap: np.stack([physical[w,e,cap] for w in assign.WORLDS for e in (95, 120)], axis=1)
            for cap in (2, 4)}


def run(root, smoke):
    old = pd.read_csv(HERE.parent / "e413" / "metrics.csv").set_index(["seed","stage","world","method","end"])
    frozen = pd.read_csv(HERE.parent / "e440" / "rules.csv").query(
        "method=='fixed' and boundary=='carry'").set_index(["seed","scope"])
    bounds, records = [], []
    for seed in ([10] if smoke else range(10,15)):
        stages = {stage: evaluate(root,seed,stage,old) for stage in assign.STAGES}
        for cap in (2, 4):
            values = {s: stages[s][cap] for s in assign.STAGES}
            values["joint"] = np.concatenate(list(values.values()), axis=1)
            for scope, scores in values.items():
                safe = (scores[:, :, 1:] <= np.array([0, 0, .05]) + 1e-9).all(axis=(1, 2))
                worst = scores[:, :, 0].min(1)
                for menu, mask in SUBSETS.items():
                    valid = np.flatnonzero(mask & safe)
                    passed = np.flatnonzero(mask & safe & (worst >= .5 - 1e-9))
                    best = valid[worst[valid].argmax()] if len(valid) else None
                    bounds.append(dict(seed=seed, scope=scope, cap=cap, menu=menu, candidates=mask.sum(),
                                       safe=len(valid), passed=len(passed),
                                       best_rule=" ".join(NAMES[k] for k in GRID[best]) if best is not None else "",
                                       worst_saving=worst[best] if best is not None else np.nan))
                    if menu == "eleven":
                        assert bool(len(passed)) == frozen.loc[seed, scope].feasible
                for rule, water, air in zip(GRID, safe, worst):
                    records.append(dict(seed=seed, scope=scope, cap=cap, rule=" ".join(NAMES[k] for k in rule),
                                        safe=water, worst_saving=air, half=water and air>=.5-1e-9))
    if smoke:
        print("all terminal choices and baseline policies verified on both periods of seed 10")
        return
    pd.DataFrame(bounds).to_csv(HERE / "bounds.csv", index=False)
    pd.DataFrame(records).to_csv(HERE / "profiles.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.root, a.smoke)
