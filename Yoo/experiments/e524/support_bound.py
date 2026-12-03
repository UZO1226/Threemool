"""Separate the cost of freezing 45-minute commands and freezing unsupported paths."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e515"))
import early

PROJECT = "e524_supported_early_changes"


def prepare_supported(root, seed, stage, source, logs):
    cases, plans, full = early.prepare(root, seed, stage)
    support = []
    for w, world in enumerate(early.edit.WORLDS):
        day, member, code = cases[w][:3]
        active = np.flatnonzero(code)
        decisions = logs.query("stage==@stage and world==@world").set_index(["day", "member"])
        actual = decisions.loc[list(zip(day[active], member[active]))]
        base = plans[w]["parent"].copy()
        np.testing.assert_array_equal(base[active], actual.parent)
        base[active] = actual.at45
        plans[w]["flex"] = base
        known = np.zeros(len(day), bool)
        known[active] = actual.neighbors > 0
        support.append(known)
        with np.load(source / f"{stage}_{world}_baseline.npz") as f:
            np.testing.assert_array_equal(f["mask"] % 4, base % 4)
            np.testing.assert_array_equal(f["mask"][~known], base[~known])
        assert all(m in choices for m, choices in zip(base, full[w]))
    return cases, plans, full, support


def study(root, seed):
    history = pd.read_csv(HERE.parent / "e512" / "bounds.csv")
    later = pd.read_csv(HERE.parent / "e523" / "by_seed.csv")
    source = root / "e520_suffix_cost_contrasts" / f"s{seed}"
    logs = pd.read_csv(source / "decisions.csv").query("method=='baseline'")
    results, witnesses = [], []
    for stage in ("fit", "check"):
        cases, plans, full, support = prepare_supported(root, seed, stage, source, logs)
        scores = {}
        for free in (False, True):
            for allow_gap in (False, True):
                menus = []
                for w, world_menu in enumerate(full):
                    menu = []
                    for r, opts in enumerate(world_menu):
                        base = plans[w]["flex"][r]
                        if not allow_gap and not support[w][r]:
                            opts = np.array([base])
                        if not free:
                            opts = opts[opts % 4 == base % 4]
                        assert len(opts) and base in opts
                        menu.append(opts)
                    menus.append(menu)
                for physical in (False, True):
                    minimum, rows = early.solve(cases, plans, menus, "flex", False, physical)
                    scores[free, allow_gap, physical] = np.inf if minimum is None else minimum
                    key = dict(seed=seed, stage=stage, free45=free, allow_gap=allow_gap,
                               objective="flow" if physical else "command")
                    results.append(dict(**key, feasible=minimum is not None, minimum=minimum))
                    witnesses.extend(dict(**key, **row) for row in rows)
                    if not free and minimum is not None:
                        assert minimum == 0
                assert scores[free, allow_gap, True] <= scores[free, allow_gap, False]
        for physical in (False, True):
            a, b, c, d = [scores[f,g,physical] for f,g in ((False,False),(False,True),(True,False),(True,True))]
            assert a >= max(b,c) and min(b,c) >= d
            prior = later.query("seed==@seed and mode=='all'")[stage].item()
            assert bool(prior) == np.isfinite(a)
            broad = history.query("seed==@seed and stage==@stage and mode=='member' and scope in ['raw','refit']")
            assert len(broad) == 2 and broad.period.all() == np.isfinite(d)
    out = root / PROJECT / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out / "bounds.csv", index=False)
    pd.DataFrame(witnesses).to_csv(out / "witness.csv", index=False)
    print(seed, "four menus, two objectives and operating flows verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    a = p.parse_args()
    if a.seed is not None:
        study(a.root, a.seed)
    else:
        for name in ("bounds", "witness"):
            df = pd.concat([pd.read_csv(a.root / PROJECT / f"s{s}" / f"{name}.csv") for s in range(10, 15)])
            df.to_csv(HERE / f"{name}.csv", index=False)
            if name == "bounds":
                df.query("objective=='flow'").pivot(index=["seed","free45","allow_gap"], columns="stage",
                                                    values="feasible").to_csv(HERE / "by_seed.csv")
