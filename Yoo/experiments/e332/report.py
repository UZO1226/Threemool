"""Recalculate paired physical outcomes and summarize actuator activity from all seeds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARMS = ("original", "conditional", "pooled", "suppress")
COUNTS = ("requested", "unchanged", "partial", "cancelled", "postpark_changed")
FIELDS = ("air", "nh", "do", "mean_nh4", "saving_pct")


def physical(trace, end):
    a, n, o = (trace[key][:, :end] for key in ("air", "nh4", "max_do"))
    episodes = len(a)
    return np.array([a.sum()*.25/episodes, (n>4).sum()*15/episodes,
                     (o>2).sum()*15/episodes, n.mean()])


def summarize(root):
    output = root / "e332_bounded_cuts"
    tables, diagnostics, pairs = [], [], []
    for seed in range(10, 15):
        for stage in ("fit", "check"):
            case = Path(f"s{seed}") / stage
            table = pd.read_csv(output / case / "scores.csv")
            table = table[table.horizon.isin(("day", "total"))].copy()
            tables.append(table.drop(columns=list(COUNTS)))
            for world in ("raw", "refit"):
                old = root / "e325_overnight" / case / world
                with np.load(old / "neutral.npz") as saved:
                    base = dict(saved)
                paths = {}
                for arm in ARMS:
                    path = old / "interleaved.npz" if arm == "original" else output / case / world / (arm + ".npz")
                    with np.load(path) as saved:
                        trace = dict(saved)
                    paths[arm] = trace
                    subset = table[(table.world == world) & (table.arm == arm)]
                    for horizon, end in (("day", 95), ("total", 120)):
                        y, x = physical(trace, end), physical(base, end)
                        delta = y-x
                        score = np.r_[delta, -100*delta[0]/x[0]]
                        row = subset[subset.horizon == horizon].iloc[0]
                        np.testing.assert_allclose(score, row[list(FIELDS)].to_numpy(float), rtol=0, atol=1e-8)
                        safe = (delta[1:] <= [0., 0., .05]).all()
                        assert (safe and score[-1]>0) == row.positive
                        assert (safe and score[-1]>=.5) == row.half
                    if arm != "original":
                        counts = trace["counts"].sum(axis=0)
                        np.testing.assert_array_equal(counts, subset.iloc[0][list(COUNTS)].to_numpy(int))
                        diagnostics.append(dict(seed=seed, stage=stage, world=world, arm=arm,
                                                **dict(zip(COUNTS, counts, strict=True))))
                for other in ("original", "pooled", "suppress"):
                    diff = paths["conditional"]["air"] != paths[other]["air"]
                    pairs.append(dict(seed=seed, stage=stage, world=world, other=other,
                                      changed_episodes=int(diff.any(axis=1).sum()), episodes=len(diff)))
    full = pd.concat(tables, ignore_index=True)
    assert len(full) == 160
    decisions = full.groupby(["arm", "seed", "stage"])[["positive", "half"]].all()
    both = decisions.groupby(["arm", "seed"]).all().add_suffix("_both")
    decisions.join(both).to_csv(HERE / "by_seed.csv")
    full.to_csv(HERE / "metrics.csv", index=False)
    first = pd.read_csv(HERE.parent / "e329/historical_metrics.csv")
    first = first[first.method == "first_only"]
    keys = ["seed", "stage", "world", "horizon"]
    conditioned = full[full.arm == "conditional"]
    reference = conditioned.merge(first[keys + ["passed", *FIELDS]], on=keys, validate="one_to_one",
                                  suffixes=("", "_first"))
    assert len(reference) == 40
    reference.to_csv(HERE / "first_window.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(HERE / "activity.csv", index=False)
    pd.DataFrame(pairs).to_csv(HERE / "paired_paths.csv", index=False)
    six = pd.read_csv(HERE.parent / "e330/six_conditions.csv")[["seed", "world"]]
    target = full[(full.stage == "fit") & (full.horizon == "total")].merge(six, on=["seed","world"])
    target.to_csv(HERE / "six_conditions.csv", index=False)
    print(full.groupby(["arm","horizon"])[["positive","half"]].sum().to_string())
    print(both.groupby(level=0).sum().to_string())
    print(target.groupby("arm").positive.sum().to_string())
    print(pd.DataFrame(diagnostics).groupby("arm")[list(COUNTS)].sum().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
