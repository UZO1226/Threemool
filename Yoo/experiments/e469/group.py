"""Aggregate frozen schedule probabilities over verified physical equivalence classes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e466"))
import assign

METHODS = ("original", "first_sum", "first_mean", "full_sum", "full_mean")


def representatives(groups, prob):
    members = [np.flatnonzero(groups == label) for label in np.unique(groups)]
    winners = np.array([g[prob[g].argmax()] for g in members])
    sums = np.array([prob[g].sum() for g in members])
    means = sums / np.array([len(g) for g in members])
    # A tied class is represented by the smallest of the tied representatives.
    return tuple(winners[score == score.max()].min() for score in (sums, means))


def equivalent(labels):
    return labels[:, None] == labels[None, :]


def select(paths, masks, actions, codes, probs):
    rows = np.arange(len(codes))
    original = probs.argmax(axis=1)
    chosen = np.tile(original, (len(METHODS), 1))
    details = []
    for i in rows[codes > 0]:
        start = 6 * ((codes[i] - 1) // 3) + 14
        trace = paths[:, i]
        _, full = np.unique(trace[:, start:start + 4, 0], axis=0, return_inverse=True)
        _, observed = np.unique(trace.reshape(len(masks), -1), axis=0, return_inverse=True)
        np.testing.assert_array_equal(equivalent(full), equivalent(observed))
        collapse = actions[0, i, 0] == actions[0, i, 1]
        first = masks >> 1 if collapse else masks
        assert (equivalent(full) | ~equivalent(first)).all()
        chosen[1:3, i] = representatives(first, probs[i])
        chosen[3:5, i] = representatives(full, probs[i])
        details.append(dict(row=i, first_collapsed=collapse, first_classes=len(np.unique(first)),
                            full_classes=len(np.unique(full)),
                            causal_pairs=int(np.triu(equivalent(first), 1).sum()),
                            full_pairs=int(np.triu(equivalent(full), 1).sum())))
    return chosen, details


def run(root, smoke):
    metrics, pairs, changes = [], [], []
    for seed in ([10] if smoke else range(10, 15)):
        folder = f"s{seed}"
        for stage in assign.STAGES:
            for world in assign.WORLDS:
                cell = dict(seed=seed, stage=stage, world=world)
                prefix = f"{stage}_{world}"
                base = root / "e463_period_constraint_policy" / folder
                with np.load(root / "e416_four_flow_choices" / folder / (prefix + ".npz")) as branch, np.load(
                        root / "e325_overnight" / folder / stage / world / "neutral.npz") as off, np.load(
                        base / (prefix + "_period_probs.npz")) as law, np.load(
                        base / (prefix + "_period.npz")) as actual:
                    for key in ("day", "member"):
                        for source in (off, law, actual):
                            np.testing.assert_array_equal(branch[key], source[key])
                    masks = law["masks"]
                    assert len(masks) == 11 and np.all(np.diff(masks) > 0)
                    paths = branch["paths"][masks]
                    prob = law["prob"]
                    np.testing.assert_allclose(prob.sum(1), 1., rtol=0, atol=1e-12)
                    ids, info = select(paths, masks, branch["actions"], branch["code"], prob)
                    np.testing.assert_array_equal(actual["mask"], masks[ids[0]])
                    day, member = branch["day"], branch["member"]
                    for record in info:
                        i = record.pop("row")
                        pairs.append(dict(**cell, day=day[i], member=member[i], **record))
                    ref = np.stack([off[k] for k in ("air", "nh4", "max_do")], axis=-1)
                    rows = np.arange(len(day))
                    baseline = paths[ids[0], rows]
                    for method, choice in zip(METHODS, ids):
                        trace = paths[choice, rows]
                        changes.append(dict(**cell, method=method, changed_masks=(choice != ids[0]).sum(),
                                            changed_paths=np.any(trace != baseline, axis=(1, 2)).sum()))
                        for endpoint, length in (("day", 95), ("carry", 120)):
                            neutral = assign.raw.measures(ref[:, :length]).mean(0)
                            diff = assign.raw.measures(trace[:, :length]).mean(0) - neutral
                            saving = -100 * diff[0] / neutral[0]
                            safe = (diff[1:] <= np.array([0, 0, .05]) + 1e-9).all()
                            metrics.append(dict(**cell, method=method, endpoint=endpoint, safe=safe,
                                                half=safe and saving >= .5 - 1e-9,
                                                **dict(zip(assign.VALUES, (saving, *diff)))))
    table = pd.DataFrame(metrics)
    keys = ["seed", "stage", "world", "endpoint"]
    primary = table.query("method=='original'").set_index(keys)
    anchor = pd.read_csv(HERE.parent / "e463" / "metrics.csv").query("method=='period'").set_index(keys).loc[primary.index]
    np.testing.assert_allclose(primary[list(assign.VALUES)], anchor[list(assign.VALUES)], atol=1e-8, rtol=0)
    np.testing.assert_array_equal(primary.half, anchor.half)
    if smoke:
        print("120-step equivalence and original physical totals verified on seed 10")
        return
    table.to_csv(HERE / "metrics.csv", index=False)
    table.groupby(["method", "seed", "stage"]).half.all().unstack().to_csv(HERE / "by_seed.csv")
    pd.DataFrame(pairs).to_csv(HERE / "active_classes.csv", index=False)
    pd.DataFrame(changes).to_csv(HERE / "changes.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.root, a.smoke)
