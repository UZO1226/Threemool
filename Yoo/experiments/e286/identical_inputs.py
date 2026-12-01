"""Count incompatible training labels at exactly equal observations or frozen features."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from profiles import HistoricalStudy, WORLDS, choose


def compare(inputs, best, eligible, predicted):
    assert np.isfinite(inputs).all() and eligible[:, 0].all()
    groups, inverse, counts = np.unique(inputs, axis=0, return_inverse=True, return_counts=True)
    group_count = len(groups)
    label_counts = np.zeros((group_count, 4), dtype=int)
    np.add.at(label_counts, (inverse, best), 1)
    eligible_counts = np.zeros_like(label_counts)
    np.add.at(eligible_counts, inverse, eligible)
    shared = (eligible_counts[:, 1:] == counts[:, None]).any(axis=1)
    conflict = (label_counts > 0).sum(axis=1) > 1
    choice_min = np.full(group_count, 4)
    choice_max = np.full(group_count, -1)
    np.minimum.at(choice_min, inverse, predicted)
    np.maximum.at(choice_max, inverse, predicted)
    np.testing.assert_array_equal(choice_min, choice_max)
    opportunity = eligible[:, 1:].any(axis=1)
    forced = (counts - label_counts.max(axis=1)).sum()
    actual = (predicted != best).sum()
    assert actual >= forced and np.all(~shared[inverse] | opportunity)
    return dict(rows=len(inputs), groups=group_count, repeated_rows=counts[counts>1].sum(),
                conflicting_groups=conflict.sum(), conflicting_rows=counts[conflict].sum(),
                min_best_label_errors=forced, fitted_best_label_errors=actual,
                opportunity_rows=opportunity.sum(), common_opportunity_rows=counts[shared].sum(),
                opportunity_without_common=(opportunity & ~shared[inverse]).sum(),
                fitted_ineligible=(~eligible[np.arange(len(inputs)), predicted]).sum())


def toy():
    # First pair has different best labels and a common feasible action. Second pair has none.
    x = np.array([[0.], [0.], [1.], [1.], [2.]])
    best = np.array([1, 2, 1, 0, 3])
    eligible = np.array([[1,1,1,0], [1,1,1,0], [1,1,0,0], [1,0,0,0], [1,0,0,1]], bool)
    chosen = np.array([2, 2, 1, 1, 0])
    m = compare(x, best, eligible, chosen)
    assert (m["min_best_label_errors"], m["fitted_best_label_errors"]) == (2, 3)
    assert (m["opportunity_rows"], m["common_opportunity_rows"], m["fitted_ineligible"]) == (4, 3, 1)
    assert (m["repeated_rows"], m["conflicting_groups"], m["opportunity_without_common"]) == (4, 2, 1)
    perm = [2,3,4,0,1]
    assert compare(x[perm], best[perm], eligible[perm], chosen[perm]) == m


def check_opening_precision(root, seed):
    """Recompute equal sensor vectors at several positions and as single inputs."""
    study = HistoricalStudy(seed, root / "e286_paired_profiles")
    rows = []
    with np.load(study.out / "training_raw.npz") as source, np.load(study.out / "head_soft_actor.npz") as head:
        mask = source["step"] == 0
        obs, days, archived = (source[k][mask] for k in ("obs", "day", "hidden"))
        np.testing.assert_array_equal(study.head.hidden(obs), archived)
        for day in np.unique(days):
            keep = days == day
            one = obs[keep][:1]
            np.testing.assert_array_equal(obs[keep], np.repeat(one, keep.sum(), axis=0))
            repeated = study.head.hidden(np.repeat(one, len(obs), axis=0))
            single = study.head.hidden(one)
            variants = np.concatenate([archived[keep], repeated, single])
            decisions = choose(head, variants)
            rows.append(dict(seed=seed, day=day, archived_variants=len(np.unique(archived[keep], axis=0)),
                             repeated_variants=len(np.unique(repeated, axis=0)),
                             max_feature_difference=np.ptp(variants, axis=0).max(),
                             chosen_variants=len(np.unique(decisions))))
    return rows


def audit(root, seed):
    folder = root / "e286_paired_profiles" / f"s{seed}"
    fields = ("obs", "hidden", "step", "day", "world", "member", "outcomes")
    blocks = []
    for world in WORLDS:
        with np.load(folder / f"training_{world}.npz") as data:
            blocks.append({key: data[key] for key in fields})
    d = {key: np.concatenate([b[key] for b in blocks]) for key in fields}
    c = d["outcomes"]
    change = c - c[:, :1]
    eligible = ((change[:,:,0] < 0) & (change[:,:,1] <= 0) & (change[:,:,2] <= 0)
                & (change[:,:,3] <= .05) & (c[:, :1, 0] > 0))
    eligible[:, 0] = True
    with np.load(folder / "targets.npz") as target:
        for key in ("step", "day", "world", "member"):
            np.testing.assert_array_equal(d[key], target[key])
        np.testing.assert_array_equal(eligible, target["eligible"])
        best = target["hard"].argmax(axis=1)
        np.testing.assert_array_equal(best, target["soft"].argmax(axis=1))
        # Candidate order settles exact ties in both the physical comparison and stored targets.
        np.testing.assert_array_equal(best, np.where(eligible, c[:,:,0], np.inf).argmin(axis=1))
    rows = []
    for key, method in (("obs", "soft_raw"), ("hidden", "soft_actor")):
        with np.load(folder / f"head_{method}.npz") as head:
            predicted = choose(head, d[key].astype(float))
        for name, keep in (("all", np.ones(len(best), bool)), ("opening", d["step"] == 0),
                           ("later", d["step"] > 0)):
            rows.append(dict(seed=seed, input=key, subset=name,
                             **compare(d[key][keep], best[keep], eligible[keep], predicted[keep])))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seeds", nargs="+", type=int, choices=range(10, 15))
    p.add_argument("--opening-precision", action="store_true")
    args = p.parse_args()
    toy()
    summarize = check_opening_precision if args.opening_precision else audit
    print(pd.DataFrame([row for s in args.seeds for row in summarize(args.root, s)]).to_csv(index=False), end="")
