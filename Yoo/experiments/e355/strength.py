"""Estimate attainable physical outcomes from three early cut strengths."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e341"))
import capacity

NAMES = ("full", "half", "cancel")


def load_cell(root, seed, stage, world):
    cell = Path(f"s{seed}") / stage / world
    old = root / "e325_overnight" / cell
    late = root / "e344_pulse_halves" / cell.parent / (world + ".npz")
    half = root / "e354_half_cuts" / cell / "early.npz"
    with np.load(old / "interleaved.npz") as f, np.load(old / "neutral.npz") as n, np.load(late) as l, np.load(half) as h:
        day, member, code = [f[k] for k in ("day", "member", "code")]
        for data in (n, l, h):
            np.testing.assert_array_equal(data["day"], day)
            np.testing.assert_array_equal(data["member"], member)
        for data in (l, h):
            np.testing.assert_array_equal(data["code"], code)
        original, neutral = [np.stack([a[k] for k in ("air", "nh4", "max_do")], axis=-1) for a in (f, n)]
        plan = f["scale"][:, :95]
        age = np.arange(95) - (6 * ((code - 1) // 3))[:, None]
        cut = (code[:, None] > 0) & (age >= 0) & (age < 6) & (plan < 1000)
        use_late = cut.any(axis=1)
        cancel_plan = np.where(use_late[:, None], l["scale"], plan)
        np.testing.assert_array_equal(cancel_plan, np.where(cut, 1000, plan))
        np.testing.assert_array_equal(h["scale"], np.where(cut, 1000 - (1000-plan)//2, plan))
        paths = np.stack((original, h["trace"], np.where(use_late[:, None,None], l["late"], original)))
        first = np.where(use_late, cut.argmax(axis=1), 120)
        prefix = np.arange(120) < first[:, None]
        for path in paths[1:]:
            np.testing.assert_array_equal(path[prefix], original[prefix])
    return day, member, paths, neutral, capacity.contributions(paths, neutral)


def enumerate_dates(cells):
    # Fixed days contribute even when all three policies have the same cost.
    by_world = [np.stack([c[-1][c[0] == d].sum(axis=0) for d in np.unique(c[0])]) for c in cells.values()]
    cost = np.concatenate(by_world, axis=2)
    choices = (cost != cost[:, :1]).any(axis=(1, 2, 3))
    fixed = cost[~choices, 0].sum(axis=0)
    vary = cost[choices]
    n = len(vary)
    count = 3**n
    best = -np.inf
    for start in range(0, count, 4096):
        selection = (np.arange(start, min(start+4096, count))[:, None] // (3**np.arange(n))) % 3
        result = vary[np.arange(n), selection].sum(axis=1) + fixed
        safe = (result[:, :, 1:] <= capacity.LIMIT[1:] + 1e-9).all(axis=(1,2))
        if safe.any():
            best = max(best, (-result[safe, :, 0].max(axis=1)).max())
    return n, count, best


def evaluate_pair(root, seed, stage):
    tables = ([], [], [], [])
    cells = {w: load_cell(root, seed, stage, w) for w in ("raw", "refit")}
    key = dict(seed=seed, stage=stage)
    capacity.evaluate(cells, "calendar", key, tables)
    dates, count, best = enumerate_dates(cells)
    cal = tables[0][0]
    assert np.isfinite(best) == cal["feasible"]
    if cal["feasible"]:
        np.testing.assert_allclose(cal["exact"], best, atol=1e-7, rtol=0)
    for mode in ("paired_member", "free"):
        if mode == "free":
            for w, cell in cells.items():
                capacity.evaluate({w:cell}, mode, key, tables)
        else:
            capacity.evaluate(cells, mode, key, tables)
    enumeration = dict(**key, distinct_dates=dates, calendars=count, best=best if np.isfinite(best) else np.nan)
    return tables, enumeration


def run(root):
    combined = ([], [], [], [])
    enumerations = []
    for seed in range(10, 15):
        for stage in ("fit", "check"):
            tables, summary = evaluate_pair(root, seed, stage)
            for target, rows in zip(combined, tables):
                target.extend(rows)
            enumerations.append(summary)
            print(seed, stage, "verified", flush=True)
    bounds, witness, metrics, minima = map(pd.DataFrame, combined)
    if len(witness):
        witness["policy"] = [NAMES[i] for i in witness.action]
    seeds = bounds.groupby(["seed", "stage", "mode"]).agg(feasible=("feasible", "all"),
        positive=("positive","all"), half=("half","all"), worst=("exact","min")).reset_index()
    seeds.loc[~seeds.feasible,"worst"] = np.nan
    ranks = seeds.pivot(index=["seed", "stage"],columns="mode",values="worst").fillna(-np.inf)
    assert (ranks.calendar <= ranks.paired_member + 1e-7).all()
    assert (ranks.paired_member <= ranks.free + 1e-7).all()
    for name, table in (("bounds",bounds), ("witness",witness), ("metrics",metrics), ("minima",minima),
                        ("by_seed",seeds), ("enumerated",pd.DataFrame(enumerations))):
        table.to_csv(HERE / (name + ".csv"),index=False)
    print(seeds.groupby(["mode","stage"]).half.sum())
    print(seeds.groupby(["mode","seed"]).half.all().groupby("mode").sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
