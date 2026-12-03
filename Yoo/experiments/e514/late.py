"""Evaluate all same-date reallocations of the two commands committed at 60 minutes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e501"))
import allocation as previous

info = previous.info
PROJECT = "e514_late_matched_allocation"
METHODS = ("frozen", "flow", "water", "anticipate")
CONTROLS = ("actual", "hold45", "commands", "paths")
COUNTS = np.array([m.bit_count() for m in range(16)])
NAMES = ["saving_pct", "nh", "do", "mean_nh"]


def matched(moves, provisional, parent, locked, ids):
    # One permutation moves both worlds' suffixes. The recipient owns the prefix.
    assigned = (provisional % 4)[None, :] | (moves[previous.PERMS] & ~3)
    np.testing.assert_array_equal(assigned[0], moves)
    feasible = (COUNTS[assigned ^ parent] <= 2) & (COUNTS[assigned] <= 3)
    feasible &= (~locked | (assigned == provisional))
    changed = np.count_nonzero(assigned != provisional, axis=1)
    nominal = feasible.all(1) & (changed == changed[0])
    labels = ids[np.arange(5), assigned]
    physical = (labels != ids[np.arange(5), provisional]).sum(1)
    return assigned, labels, nominal, nominal & (physical == physical[0])


def physical_ids(paths):
    # Each ID is only compared within a given recipient.
    ids = np.empty((paths.shape[1], len(paths)), int)
    for r in range(paths.shape[1]):
        trace = paths[:, r].reshape(len(paths), -1)
        ids[r] = np.unique(trace, axis=0, return_inverse=True)[1]
    return ids


def load_stage(root, src, seed, stage, method, cells, decisions):
    states = []
    for w, cell in zip(previous.WORLDS, cells):
        day, member, code = cell[:3]
        rows = np.arange(len(day))
        with np.load(src/f"{stage}_{w}_{method}.npz") as f:
            moves = f["mask"]
            for key, val in (("day",day), ("member",member), ("trace",cell[5][moves, rows])):
                np.testing.assert_array_equal(f[key], val)
        active = np.flatnonzero(code)
        state = decisions.loc[stage, w, method].set_index(["day","member"])
        log = state.loc[list(zip(day[active], member[active]))]
        assert len(log) == len(state) == len(active)
        np.testing.assert_array_equal(log.chosen, moves[active])
        provisional = moves.copy()
        provisional[active] = log.at45
        locked = code == 0
        locked[active] = (log.neighbors == 0) | ((log.late_neighbors == 0) & (method != "frozen"))
        # A history-free 45-minute choice is held. When the 45-minute history exists,
        # the identical calendar eligibility at 60 minutes provides at least one donor.
        if method != "frozen":
            assert ((log.neighbors == 0) == (log.late_neighbors == 0)).all()
        np.testing.assert_array_equal(moves[locked], provisional[locked])
        source = root/"e500_replan_after_first_delivery"/f"s{seed}"/f"{stage}_{w}_observed.npz"
        with np.load(source) as f:
            parent = f["mask"]
            np.testing.assert_array_equal(parent[active], log.parent)
        states.append((moves, provisional, parent, locked))
    return states


def day_costs(cells, rows, states, ids):
    allowed = np.ones((2, len(previous.PERMS)), bool)
    candidates, labels, hold, effect = [], [], [], []
    for cell, state, world_ids in zip(cells, states, ids):
        moves, plan, parent, locked = (v[rows] for v in state)
        options, signature, nominal, same_paths = matched(moves, plan, parent, locked, world_ids[rows])
        allowed &= np.stack((nominal, same_paths))
        candidates.append(options)
        labels.append(signature)
        hold.append(cell[4][rows, plan].sum(0))
        effect.append(cell[4][rows, options])
    assert allowed[:, 0].all() and (~allowed[1] | allowed[0]).all()
    outcomes = [np.stack([v[0].sum(0) for v in effect]), np.stack(hold)]
    diversity = []
    for keep in allowed:
        distinct = np.unique(np.column_stack(labels)[keep], axis=0)
        diversity.append((int(keep.sum()), len(distinct)))
        avg = []
        for cell, choices, costs, state in zip(cells, candidates, effect, states):
            own, provisional = state[:2]
            assigned = choices[keep]
            np.testing.assert_array_equal(np.sort(assigned >> 2, axis=1),
                                          np.broadcast_to(np.sort(own[rows] >> 2), assigned.shape))
            for j, r in enumerate(rows):
                step = 16+6*((cell[2][r]-1)//3) if cell[2][r] else 120
                possible = np.unique(assigned[:, j])
                prefix = cell[5][provisional[r], r, :step]
                assert (cell[5][possible, r, :step] == prefix).all()
                freq = np.bincount(assigned[:,j], minlength=16)/len(assigned)
                np.testing.assert_allclose(freq @ cell[4][r].reshape(16,-1),
                                           costs[keep, j].mean(0).ravel(), rtol=0, atol=1e-10)
            avg.append(costs[keep].mean(0).sum(0))
        outcomes.append(np.stack(avg))
    return np.stack(outcomes), diversity


def run(root, seed, pilot):
    src = root/"e513_two_stage_delivery"/f"s{seed}"
    metrics = pd.read_csv(src/"metrics.csv").set_index(["stage","world","method","end"])
    log = pd.read_csv(src/"decisions.csv").set_index(["stage","world","method"]).sort_index()
    records, dates = [], []
    for stage in ("fit", "check"):
        cells = [info.read(root, seed, stage, w, masks=np.arange(16)) for w in previous.WORLDS]
        for a,b in zip(cells[0][:3], cells[1][:3]):
            np.testing.assert_array_equal(a,b)
        day, member, code = cells[0][:3]
        ids = [physical_ids(cell[5]) for cell in cells]
        for method in METHODS:
            states = load_stage(root, src, seed, stage, method, cells, log)
            total = np.zeros((4,2,2,4))
            for date in np.unique(day):
                r = np.flatnonzero(day == date)
                np.testing.assert_array_equal(member[r], np.arange(5))
                result, diversity = day_costs(cells, r, states, ids)
                if method == "frozen":
                    np.testing.assert_allclose(result, np.broadcast_to(result[0], result.shape), atol=1e-10, rtol=0)
                    assert all(count == 1 for _, count in diversity)
                total += result
                for control, (n, different) in zip(CONTROLS[2:], diversity):
                    dates.append(dict(seed=seed, stage=stage, method=method, day=date, control=control,
                                      active=bool(code[r].any()), permutations=n, physical=different))
            for i, control in enumerate(CONTROLS):
                for wi,w in enumerate(previous.WORLDS):
                    for ei,end in enumerate((95,120)):
                        v = total[i,wi,ei].copy()
                        ok = bool((v <= info.LIMIT+1e-9).all())
                        v[0] *= -1
                        if i == 0:
                            ref = metrics.loc[stage,w,method,end]
                            np.testing.assert_allclose(v, ref[NAMES].to_numpy(float), atol=1e-8, rtol=0)
                            assert ok == ref.half
                        records.append(dict(seed=seed,stage=stage,method=method,world=w,end=end,control=control,
                                            half=ok,**dict(zip(NAMES,v))))
        if pilot:
            print(seed, stage, "identity, timing, exact expectations and unchanged control verified", flush=True)
            return
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(records).to_csv(dest/"metrics.csv", index=False)
    pd.DataFrame(dates).to_csv(dest/"dates.csv", index=False)
    print(seed, "both periods checked", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if a.seed is not None:
        run(a.root, a.seed, a.pilot)
    else:
        for name in ("metrics","dates"):
            t = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            t.to_csv(HERE/f"{name}.csv", index=False)
            if name == "metrics":
                t.groupby(["seed","method","control","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
                worst = t.groupby(["seed","stage","method","end","control"]).saving_pct.min().unstack()
                for control in CONTROLS[1:]:
                    worst[f"actual_minus_{control}"] = worst.actual - worst[control]
                worst.to_csv(HERE/"worst_saving.csv")
