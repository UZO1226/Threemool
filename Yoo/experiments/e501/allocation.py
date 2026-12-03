"""Compare response-based suffix assignments to exact same-date matched expectations."""
import argparse
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e472"))
import information as info

PERMS = np.array(list(permutations(range(5))))
WORLDS = ("raw", "refit")
PROJECT = "e501_matched_suffix_allocation"


def run(root, seed):
    results, diversity = [], []
    src = root / "e500_replan_after_first_delivery" / f"s{seed}"
    metrics = pd.read_csv(src / "metrics.csv").set_index(["stage", "world", "method", "end"])
    for stage in ("fit", "check"):
        cells = [info.read(root, seed, stage, world) for world in WORLDS]
        day, member, code = cells[0][:3]
        for x, y in zip(cells[1][:3], cells[0][:3]):
            np.testing.assert_array_equal(x, y)
        plans = {}
        for method in ("forecast", "observed", "innovation"):
            masks = []
            for wi, world in enumerate(WORLDS):
                with np.load(src / f"{stage}_{world}_{method}.npz") as f:
                    mask = f["mask"]
                    ix = np.searchsorted(info.MASKS, mask)
                    np.testing.assert_array_equal(info.MASKS[ix], mask)
                    np.testing.assert_array_equal(cells[wi][5][ix, np.arange(len(day))], f["trace"])
                    np.testing.assert_array_equal(f["day"], day)
                    np.testing.assert_array_equal(f["member"], member)
                    masks.append(mask)
            plans[method] = np.array(masks)
        for method in ("observed", "innovation"):
            moves = plans[method]
            np.testing.assert_array_equal(moves % 2, plans["forecast"] % 2)
            for control, labels in (("first", moves % 2), ("forecast", plans["forecast"])):
                expected = np.zeros((2, 2, 4))
                actual = np.zeros_like(expected)
                for date in np.unique(day):
                    r = np.flatnonzero(day == date)
                    np.testing.assert_array_equal(member[r], np.arange(5))
                    assert np.unique(code[r]).size == 1
                    group = labels[:, r].T
                    perm = PERMS[(group[PERMS] == group).all(axis=(1, 2))]
                    alternatives = []
                    for wi, world in enumerate(WORLDS):
                        ds, paths = cells[wi][4:6]
                        own = moves[wi, r]
                        assigned = own[perm]
                        if control == "forecast":
                            ref = plans["forecast"][wi, r]
                            assert ((assigned != ref).sum(axis=1) == (own != ref).sum()).all()
                        indices = np.searchsorted(info.MASKS, assigned)
                        costs = ds[r, indices]
                        expected[wi] += costs.mean(0).sum(0)
                        actual[wi] += costs[0].sum(0)
                        distinct = []
                        for i, row in enumerate(r):
                            donors = np.flatnonzero((group == group[i]).all(1))
                            choices = np.searchsorted(info.MASKS, own[donors])
                            np.testing.assert_allclose(ds[row, choices].mean(0), costs[:, i].mean(0), atol=1e-10)
                            possible = np.unique(choices)
                            traces = paths[possible, row]
                            step = 15 + 6*((code[row]-1)//3) if code[row] else 120
                            assert (traces[:, :step] == traces[:1, :step]).all()
                            _, identity = np.unique(traces.reshape(len(possible), -1), axis=0, return_inverse=True)
                            distinct.append(identity[np.searchsorted(possible, indices[:, i])])
                        alternatives.extend(distinct)
                    diversity.append(dict(seed=seed, stage=stage, day=date, active=bool(code[r[0]]),
                                          method=method, control=control, permutations=len(perm),
                                          physical=len(np.unique(np.stack(alternatives, axis=1), axis=0))))
                for wi, world in enumerate(WORLDS):
                    for ei, end in enumerate((95, 120)):
                        a = actual[wi, ei]
                        v = expected[wi, ei]
                        ref = metrics.loc[stage, world, method, end]
                        np.testing.assert_allclose([-a[0], *a[1:]], ref[["saving_pct", "nh", "do", "mean_nh"]].to_numpy(float), atol=1e-8)
                        results.append(dict(seed=seed, stage=stage, method=method, control=control, world=world,
                                            end=end, actual_saving=-a[0], expected_saving=-v[0], advantage=v[0]-a[0],
                                            expected_nh=v[1], expected_do=v[2], expected_mean_nh=v[3],
                                            actual_half=ref.half, expected_half=(v <= info.LIMIT+1e-9).all()))
    dest = root / PROJECT / f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(dest / "metrics.csv", index=False)
    pd.DataFrame(diversity).to_csv(dest / "dates.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    args = parser.parse_args()
    if args.seed is not None:
        run(args.root, args.seed)
    else:
        for name in ("metrics", "dates"):
            pd.concat([pd.read_csv(args.root / PROJECT / f"s{s}" / f"{name}.csv") for s in range(10, 15)]).to_csv(HERE / f"{name}.csv", index=False)
