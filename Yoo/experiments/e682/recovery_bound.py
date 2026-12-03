"""Measure feasible follow-up choices after each observed policy prefix."""
from argparse import ArgumentParser
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from contexts import HERE, prior
from e682.route import MODES
from first_tables import solve


def bounds(bank, decisions, name):
    ids = pd.MultiIndex.from_frame(bank.frame[prior.KEY])
    selected = decisions.set_index(prior.KEY).loc[ids, "arm"].to_numpy(int)
    assert len(selected) == len(ids) and ((0 <= selected) & (selected < 12)).all()
    groups = bank.frame.groupby(prior.nearby.policy.KEY).indices
    for (seed, stage), _ in bank.frame.groupby(["seed", "stage"]):
        for minute, count in ((45, 4), (60, 2)):
            costs, options, rows = {}, {}, {}
            for world in ("raw", "refit"):
                r = rows[world] = groups[seed, stage, world]
                arms = options[world] = selected[r, None] // count * count + np.arange(count)
                effect = bank.delta[r[:, None], arms].copy() / len(r)
                effect[..., 0] *= 100 / bank.base[r, :, 0].mean(axis=0)
                costs[world] = effect.reshape(len(r), count, 8)
            id_cols = prior.nearby.policy.ID
            np.testing.assert_array_equal(bank.frame.iloc[rows["raw"]][id_cols],
                                          bank.frame.iloc[rows["refit"]][id_cols])
            for scope in ("raw", "refit", "paired"):
                worlds = ("raw", "refit") if scope == "paired" else (scope,)
                pick = solve(np.concatenate([costs[w] for w in worlds], axis=-1))
                for w in worlds if pick is not None else ():
                    r = rows[w]
                    chosen = options[w][np.arange(len(r)), pick]
                    np.testing.assert_array_equal(selected[r] // count, chosen // count)
                    outcome = bank.delta[r, chosen].mean(axis=0)
                    outcome[:, 0] *= 100 / bank.base[r, :, 0].mean(axis=0)
                    assert (outcome <= prior.nearby.policy.LIMIT + 1e-8).all()
                yield dict(method=name, seed=seed, stage=stage, fixed_through=minute,
                           scope=scope, possible=pick is not None)


def run(root, reference, directory=None):
    bank, _, _ = prior.nearby.load(root)
    inputs = [("e674", "sensor"), ("e679", "expanded")] if reference else [("e682", m) for m in MODES]
    destination = HERE if directory is None else directory
    if directory is not None:
        modes = pd.read_csv(directory/"decisions.csv",usecols=["mode"])["mode"].unique()
        inputs = [(directory.resolve(),m) for m in modes]
    records = []
    for experiment, mode in inputs:
        decisions = pd.read_csv(HERE.parent / experiment / "decisions.csv")
        records.extend(bounds(bank, decisions.loc[decisions["mode"].eq(mode)], mode))
    table = pd.DataFrame(records)
    key = ["seed", "stage", "scope"]
    if reference:
        old = pd.read_csv(HERE.parent / "e676/bounds.csv").query("mode=='local'").set_index(key)
        repeated = table.query("method=='sensor' and fixed_through==45").set_index(key)
        pd.testing.assert_series_equal(old.possible.sort_index(), repeated.possible.sort_index())
    cells = table.pivot(index=["method", "seed", "stage", "fixed_through"], columns="scope", values="possible")
    cells["independent"] = cells.raw & cells.refit
    assert (cells.paired <= cells.independent).all()
    by_time = cells.unstack("fixed_through")
    for scope in ("raw", "refit", "independent"):
        assert (by_time[scope, 60] <= by_time[scope, 45]).all()
    result = cells[["paired", "independent"]].stack().unstack("stage")
    result["both"] = result.fit & result.check
    prefix = "reference_" if reference else ""
    table.to_csv(destination / f"{prefix}recovery_bounds.csv", index=False)
    result.to_csv(destination / f"{prefix}recovery_by_seed.csv")
    print(result.groupby(["method", "fixed_through", "scope"]).sum().to_string(), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--reference", action="store_true")
    choices.add_argument("--decisions-dir",type=Path)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="Unrecognized options detected", category=RuntimeWarning)
    run(args.root, args.reference, args.decisions_dir)
