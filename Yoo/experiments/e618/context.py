"""Measure physically achievable rank mixtures shared by observable operating state."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e597 import shared
from e617 import capacity

mixture = capacity.mixture
COLUMNS = {
    "plan": ["parent"],
    "delivery": ["parent", "delivery"],
    "trend": ["parent", "rising"],
    "both": ["parent", "delivery", "rising"],
}


def load(root, seeds):
    bank, frames = {}, []
    menus = mixture.part.read(mixture.shortlist.HERE / "menus.csv")
    for seed in seeds:
        for stage in ("fit", "check"):
            raw, _ = shared.data(root, seed, stage)
            keys = ["world", "day", "member"]
            source = raw.set_index(keys, verify_integrity=True)
            for world, block in zip(mixture.WORLDS, mixture.load(root, menus, seed, stage)):
                g, delta, base, _ = block
                tag = source.loc[pd.MultiIndex.from_frame(g[keys])]
                np.testing.assert_array_equal(tag.parent.values, g.parent.values)
                np.testing.assert_array_equal(tag.change_nh.values, g.change_nh.values)
                active = g.program.notna()
                assert g.loc[active, "change_nh"].notna().all()
                assert (g.parent.notna() == active).all()
                f = g[keys].assign(seed=seed, stage=stage, parent=g.parent.fillna(-1).astype(int),
                                   change_nh=g.change_nh, delivery=np.where(active, tag.delivery, -1),
                                   rising=np.where(active, g.change_nh > 0, -1))
                frames.append(f)
                bank[seed, stage, world] = delta, base
    return pd.concat(frames, ignore_index=True), bank


def prepare(frame, bank, cols):
    f = frame.assign(leaf=frame.groupby(cols, sort=True).ngroup())
    lookup = f[["leaf", *cols]].drop_duplicates().set_index("leaf").sort_index()
    counts = f.query("parent>=0").groupby(["leaf", "stage"]).agg(days=("day", "nunique"), paths=("day", "size"))
    cells, leaves = {}, {}
    for key, group in f.groupby(["seed", "stage", "world"], sort=False):
        delta, base = bank[key]
        weights = delta.copy() / len(delta)
        weights[..., 0] *= 100 / base[..., 0].mean(axis=0)
        leaves[key] = group.leaf.to_numpy()
        cells[key] = np.stack([weights[leaves[key] == i].sum(axis=0) for i in lookup.index])
    return lookup, counts.reset_index().join(lookup, on="leaf"), cells, leaves


def run(root, pilot):
    seeds = tuple(range(10, 11 if pilot else 15))
    frame, bank = load(root, seeds)
    prior = pd.read_csv(capacity.HERE / "bounds.csv", dtype={"seeds":str}).query("mode=='plan'").set_index(["seeds","endpoints"])
    summaries, tables, physical, supports = [], [], [], []
    for mode, cols in COLUMNS.items():
        lookup, counts, cells, leaves = prepare(frame, bank, cols)
        supports.append(counts.assign(mode=mode))
        for n in range(1, len(seeds) + 1):
            for subset in combinations(seeds, n):
                keys = [k for k in bank if k[0] in subset]
                for h in (2, 3):
                    effects = np.concatenate([cells[k][:, :, :h] for k in keys], axis=2)
                    good, bound, p = capacity.evaluate(effects)
                    ids = dict(mode=mode, seeds="-".join(map(str, subset)), size=n, endpoints=h)
                    summaries.append(ids | dict(half=good, best_saving=bound))
                    if mode == "plan":
                        ref = prior.loc[ids["seeds"], h]
                        assert good == ref.half
                        np.testing.assert_allclose(bound, ref.best_saving, atol=1e-8, rtol=0)
                    if p is None:
                        continue
                    tables.append(lookup.assign(**ids, **{f"p{i}": p[:,i] for i in range(5)}).reset_index())
                    observed = []
                    for k in keys:
                        delta, base = bank[k]
                        rows = list(mixture.metric_rows(delta, base, p[leaves[k]], dict(seed=k[0], stage=k[1], world=k[2])))
                        observed.extend(rows[:h])
                    assert all(row["water"] for row in observed)
                    np.testing.assert_allclose(min(row["saving"] for row in observed), bound, atol=1e-8, rtol=0)
                    physical.extend(ids | row for row in observed)
    bounds = pd.DataFrame(summaries)
    pivot = bounds.pivot(index=["seeds", "endpoints"], columns="mode", values="best_saving").fillna(-np.inf)
    for child in ("delivery", "trend"):
        assert (pivot[child]+1e-8 >= pivot.plan).all() and (pivot.both+1e-8 >= pivot[child]).all()
    print(bounds.groupby(["mode","endpoints","size"]).half.sum().unstack(fill_value=0).to_string(), flush=True)
    if not pilot:
        for name, data in (("bounds", bounds), ("probabilities", pd.concat(tables)), ("metrics", pd.DataFrame(physical)),
                           ("support", pd.concat(supports))):
            data.to_csv(HERE / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.root, args.pilot)
