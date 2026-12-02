"""Test every common menu of at most two executable flow sequences."""
import argparse
from itertools import combinations_with_replacement
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e440"))
import stable

PROJECT = "e443_two_sequence_capacity"
N = len(stable.MASKS)


def assignment(cells, a, b, robust):
    cost = np.concatenate([c.contributions if robust else c.contributions[:, :, :2] for c in cells], axis=2)
    first, second = cost[:, a].reshape(len(cost), -1), cost[:, b].reshape(len(cost), -1)
    for bit, candidate in enumerate((first, second)):
        if candidate.sum(0).max() <= 1e-10:
            return np.full(len(cost), bit, int), "constant"
    if np.minimum(first, second).sum(0).max() > 1e-9:
        return None, "component_floor"
    change = second - first
    active = np.any(np.abs(change) > 0, axis=1)
    if not active.any():
        return None, "identical"
    matrix = change[active].T
    allowance = -first.sum(0)
    res = milp(np.ones(active.sum()), integrality=np.ones(active.sum()), bounds=Bounds(0, 1),
               constraints=LinearConstraint(matrix, -np.inf, allowance), options={"mip_rel_gap": 0.})
    if res.status == 2:
        return None, "integer_infeasible"
    assert res.success, res.message
    bits = np.zeros(len(cost), dtype=int)
    bits[active] = np.rint(res.x).astype(int)
    assert np.where(bits[:, None], second, first).sum(0).max() <= 1e-8
    return bits, "integer_feasible"


def run(root, seed):
    old = pd.read_csv(HERE.parent / "e440" / "rules.csv").query("seed==@seed and feasible")
    bounds, routes, margins = [], [], []
    for stage in stable.STAGES:
        cells = [stable.load(root, seed, stage, w) for w in stable.WORLDS]
        np.testing.assert_array_equal(cells[0].day, cells[1].day)
        np.testing.assert_array_equal(cells[0].member, cells[1].member)
        for a, b in combinations_with_replacement(range(N), 2):
            for boundary in ("carry", "all"):
                robust = boundary == "all"
                tag = dict(seed=seed, stage=stage, left=stable.MASKS[a], right=stable.MASKS[b], boundary=boundary)
                paired, why = assignment(cells, a, b, robust)
                if paired is not None:
                    independent = [paired, paired]
                    reasons = ["paired_witness", "paired_witness"]
                else:
                    solved = [assignment([c], a, b, robust) for c in cells]
                    independent, reasons = zip(*solved)
                bounds.append(dict(**tag, paired=paired is not None, free=all(s is not None for s in independent),
                                   paired_status=why, raw_status=reasons[0], refit_status=reasons[1]))
                for world, c, bits in zip(stable.WORLDS, cells, independent):
                    if bits is None:
                        continue
                    ids = np.where(bits, b, a)
                    deltas = c.delta[np.arange(len(bits)), ids].mean(0)
                    savings = -100*deltas[:, 0]/c.air_base
                    view = slice(None) if robust else slice(2)
                    assert savings[view].min() >= .5-1e-8
                    assert (deltas[view, 1:] <= stable.LIMIT[1:]+1e-8).all()
                    margins.append(dict(**tag, world=world, min_saving_pct=savings[view].min(),
                                        max_nh=deltas[view, 1].max(), max_do=deltas[view, 2].max(),
                                        max_mean_nh4=deltas[view, 3].max()))
                    # The row order is date then member, verified against e416 and the neutral trajectories.
                    routes.append(dict(**tag, world=world, dates=",".join(np.unique(c.day)),
                                       bits="".join(str(i) for i in bits)))
    frame = pd.DataFrame(bounds)
    assert len(frame) == 264 and (frame.paired <= frame.free).all()
    index = frame.set_index(["stage", "boundary", "left", "right"])
    for record in old.itertuples():
        lo, hi = sorted((record.left, record.right))
        stages = stable.STAGES if record.scope == "joint" else [record.scope]
        for stage in stages:
            assert index.loc[(stage, record.boundary, lo, hi), "free"]
    for kind in ("paired", "free"):
        by = frame.pivot(index=["stage","left","right"], columns="boundary", values=kind)
        assert (by["all"] <= by.carry).all()
    out = root / PROJECT / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("bounds",frame),("witness",pd.DataFrame(routes)),("margins",pd.DataFrame(margins))):
        table.to_csv(out/f"{name}.csv", index=False)
    print(seed, "all 66 menus and both boundary assumptions verified", flush=True)


def report(root):
    for name in ("bounds", "witness", "margins"):
        t = pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/f"{name}.csv", dtype={"bits":str})
                       for s in range(10, 15)])
        t.to_csv(HERE/f"{name}.csv", index=False)
        if name == "bounds":
            records = []
            for (seed, boundary), group in t.groupby(["seed", "boundary"]):
                for mode in ("paired", "free"):
                    r = group.pivot(index=["left","right"], columns="stage", values=mode)
                    records.append(dict(seed=seed, boundary=boundary, mode=mode, fit=r.fit.sum(),
                                        check=r.check.sum(), joint=(r.fit & r.check).sum()))
            pd.DataFrame(records).to_csv(HERE/"by_seed.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    a = p.parse_args()
    if a.seed is None:
        report(a.root)
    else:
        run(a.root, a.seed)
