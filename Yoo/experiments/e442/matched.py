"""Enumerate all eligible same-day reassignments of frozen suffix decisions."""
import argparse
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e440"))
import stable

PROJECT = "e442_matched_revisions"
PERM = np.array(list(permutations(range(5))))
NAMES = ("air", "nh", "do", "mean_nh4")


def signatures(root, seed, stage, world):
    path = root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz"
    with np.load(path) as f:
        actions = f["actions"]
        traces = f["paths"][stable.MASKS].swapaxes(0, 1)
    rows = np.arange(len(traces))
    flags = np.zeros((len(rows), len(stable.MASKS), 4), bool)
    for a, mask in enumerate(stable.MASKS):
        for slot in range(4):
            bit = 1 << slot
            ix = bit-1 + (mask & (bit-1))
            if mask & bit:
                flags[:, a, slot] = actions[ix, rows, 1] > actions[ix, rows, 0]
    ids = np.array([np.unique(z.reshape(len(z), -1), axis=0, return_inverse=True)[1] for z in traces])
    return flags, ids


def run(root, seed):
    source = root/"e441_revise_after_first_flow"/f"s{seed}"
    prior = pd.read_csv(source/"metrics.csv").set_index(["stage", "method", "world", "correction", "end"])
    out = root/PROJECT/f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    metrics, dates, weights = [], [], []
    for stage in stable.STAGES:
        cells = [stable.load(root, seed, stage, w) for w in stable.WORLDS]
        sig = [signatures(root, seed, stage, w) for w in stable.WORLDS]
        days, members = cells[0].day, cells[0].member
        for cell in cells:
            np.testing.assert_array_equal(cell.day, days)
            np.testing.assert_array_equal(cell.member, members)
        for method in ("early", "updated"):
            original, revised = [], []
            for w in stable.WORLDS:
                with np.load(source/f"{stage}_{w}_{method}.npz") as f:
                    np.testing.assert_array_equal(f["day"], days)
                    np.testing.assert_array_equal(f["member"], members)
                    original.append(np.searchsorted(stable.MASKS, f["initial"]))
                    revised.append(np.searchsorted(stable.MASKS, f["mask"]))
            original, revised = np.array(original), np.array(revised)
            measured, shuffled = np.zeros((2, 4, 4)), np.zeros((2, 4, 4))
            for day in np.unique(days):
                rows = np.flatnonzero(days == day)
                np.testing.assert_array_equal(members[rows], np.arange(5))
                kept = np.ones(len(PERM), bool)
                candidates, labels = [], []
                for j, (flags, ident) in enumerate(sig):
                    base, actual = original[j, rows], revised[j, rows]
                    candidate = actual[PERM]
                    candidates.append(candidate)
                    ids = ident[rows, candidate]
                    labels.append(ids)
                    kept &= (base[PERM] == base).all(axis=1)
                    counts = flags[rows, candidate].sum(axis=1)
                    kept &= (counts == counts[0]).all(axis=1)
                    changes = (ids != ident[rows, base]).sum(axis=1)
                    kept &= changes == changes[0]
                assert kept[0] and np.array_equal(PERM[0], np.arange(5))
                distinct = np.unique(np.column_stack(labels)[kept], axis=0).shape[0]
                dates.append(dict(seed=seed, stage=stage, method=method, day=day,
                                  retained=kept.sum(), physical_assignments=distinct))
                for j, w in enumerate(stable.WORLDS):
                    candidate = candidates[j][kept]
                    observed = cells[j].delta[rows, revised[j, rows]]
                    sampled = cells[j].delta[rows, candidate]
                    np.testing.assert_array_equal(sampled[0], observed)
                    freq = np.stack([(candidate == k).sum(axis=0) for k in range(len(stable.MASKS))], axis=1)
                    weighted = (cells[j].delta[rows] * (freq/kept.sum())[:, :, None, None]).sum(axis=1)
                    np.testing.assert_allclose(weighted, sampled.mean(axis=0), atol=1e-8, rtol=0)
                    if distinct == 1:
                        np.testing.assert_allclose(weighted, observed, atol=1e-8, rtol=0)
                    measured[j] += observed.sum(axis=0)/len(days)
                    shuffled[j] += weighted.sum(axis=0)/len(days)
                    for i, k in np.argwhere(freq):
                        weights.append(dict(seed=seed, stage=stage, method=method, world=w, day=day, member=i,
                                            mask=stable.MASKS[k], numerator=freq[i, k], denominator=kept.sum()))
            for j, w in enumerate(stable.WORLDS):
                for h, cond in enumerate(stable.CONDITIONS):
                    a, b = measured[j, h], shuffled[j, h]
                    volume = cells[j].air_base[h]
                    end = 95 if cond == "day" else 120
                    keys = ("carry", "nh4", "water") if cond == "day" else (cond,)
                    pct = -100*a[0]/volume
                    control_saving = -100*b[0]/volume
                    safe = bool((b[1:] <= stable.LIMIT[1:] + 1e-9).all())
                    for key in keys:
                        row = prior.loc[stage, method, w, key, end]
                        np.testing.assert_allclose([*a, pct], row[[*NAMES,"saving_pct"]].to_numpy(float), atol=1e-8, rtol=0)
                    metrics.append(dict(seed=seed, stage=stage, world=w, method=method, endpoint=cond,
                                        actual_saving_pct=pct, matched_saving_pct=control_saving, extra_saving_pct=pct-control_saving,
                                        actual_half=bool(row.half), matched_half=safe and control_saving >= .5-1e-9,
                                        **{f"actual_{k}":v for k,v in zip(NAMES,a)},
                                        **{f"matched_{k}":v for k,v in zip(NAMES,b)}))
    for name, table in (("metrics", metrics), ("dates", dates), ("weights", weights)):
        pd.DataFrame(table).to_csv(out/f"{name}.csv", index=False)
    print(seed, "verified identity, physical counts and exact marginal expectations", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    a = p.parse_args()
    if a.seed is not None:
        run(a.root, a.seed)
    else:
        for name in ("metrics", "dates", "weights"):
            table = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10, 15)])
            table.to_csv(HERE / f"{name}.csv", index=False)
