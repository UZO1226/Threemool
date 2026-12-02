"""Enumerate stable sensor stumps separately and jointly across two simulation periods."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e438"))
from certificate import physical

PROJECT = "e440_stable_flow_bound"
MASKS = np.array([m for m in range(16) if m.bit_count() <= 2])
STAGES = ("fit", "check")
WORLDS = ("raw", "refit")
CONDITIONS = ("day", "carry", "nh4", "water")
FEATURES = ("nh_change", "do_change", "air_30m", "nh_now", "do_now", "flow_gap")
UNIT = np.array([.5, 15., 15., .05])
LIMIT = np.array([-.5, 0., 0., .05])


@dataclass
class Cell:
    inputs: np.ndarray
    contributions: np.ndarray
    delta: np.ndarray
    air_base: np.ndarray
    day: np.ndarray
    member: np.ndarray


def load(root, seed, stage, world):
    folder = f"s{seed}"
    with np.load(root / "e416_four_flow_choices" / folder / f"{stage}_{world}.npz") as branch, np.load(
            root / "e438_robust_flow_allocation" / folder / f"{stage}_{world}.npz") as tail, np.load(
            root / "e325_overnight" / folder / stage / world / "neutral.npz") as saved:
        paths = branch["paths"][MASKS]
        neutral = np.stack([saved[k] for k in ("air", "nh4", "max_do")], axis=-1)
        days, members = saved["day"], saved["member"]
        for other in (branch, tail):
            np.testing.assert_array_equal(other["day"], days)
            np.testing.assert_array_equal(other["member"], members)
        np.testing.assert_array_equal(tail["masks"], MASKS)
        code = branch["code"]
        rows = np.flatnonzero(code)
        t = 14 + 6*((code[rows]-1)//3)
        seen = paths[0, rows[:, None], t[:, None] + np.arange(-3, 0)]
        now = seen[:, -1, 1:].astype(np.float32).astype(float)
        earlier = seen[:, 0, 1:].astype(np.float32).astype(float)
        sensors = branch["sensors"][0, rows]
        np.testing.assert_array_equal(now[:, 0], sensors[:, 0])
        np.testing.assert_array_equal(now[:, 1], sensors[:, 2:5].max(axis=1))
        low, high = branch["actions"][0, rows, :2].T
        x = np.full((len(code), len(FEATURES)), np.inf)
        x[rows] = np.column_stack((now-earlier, .25*seen[:, -2:, 0].sum(axis=1), now, high-low))
        diffs, air = [], []
        for key in CONDITIONS:
            if key == "day":
                a, b = paths[:, :, :95], neutral[:, :95]
            elif key == "carry":
                a, b = paths, neutral
            else:
                a = np.concatenate((paths[:, :, :96], tail[key]), axis=2)
                b = np.concatenate((neutral[:, :96], tail[f"neutral_{key}"]), axis=1)
            base = physical(b)
            diff = (physical(a) - base).swapaxes(0, 1)
            assert not diff[code == 0].any()
            diffs.append(diff)
            air.append(base[:, 0].mean())
    delta = np.stack(diffs, axis=2)
    normalized = delta.copy()
    normalized[..., 0] *= 100/np.array(air)
    return Cell(x, (normalized - LIMIT)/(UNIT*len(code)), delta, np.array(air), days, members)


def key_arrays(cost, robust):
    viewed = cost if robust else cost[..., :2, :]
    return np.maximum(0, viewed.max(axis=(-1, -2))).round(10), viewed[..., 0].max(axis=-1).round(10)


def winner(loss, air):
    value = loss.min()
    best_air = air[loss == value].min()
    first = np.flatnonzero((loss == value) & (air == best_air))[0]
    return (value, best_air), np.unravel_index(first, loss.shape)


def rules(cells):
    scopes = {s: [k for k in cells if k[0] == s] for s in STAGES}
    scopes["joint"] = list(cells)
    best = {}
    for scope, keys in scopes.items():
        for robust in (False, True):
            score = [key_arrays(cells[k].contributions.sum(axis=0), robust) for k in keys]
            key, (action,) = winner(*(np.maximum.reduce(a) for a in zip(*score)))
            rule = (-1, 0., action, action)
            for kind in ("fixed", "sensor"):
                best[scope, robust, kind] = (key, rule)
    for f in range(len(FEATURES)):
        allowed = {}
        for scope, keys in scopes.items():
            values = np.unique(np.concatenate([cells[k].inputs[:, f] for k in keys]))
            allowed[scope] = values[np.isfinite(values)][:-1]
        prefixes = {}
        for k, cell in cells.items():
            order = np.argsort(cell.inputs[:, f], kind="stable")
            summed = np.cumsum(cell.contributions[order], axis=0)
            prefixes[k] = cell.inputs[order, f], np.concatenate((np.zeros_like(summed[:1]), summed))
        for i in range(0, len(allowed["joint"]), 16):
            cuts = allowed["joint"][i:i+16]
            scores = {}
            for k, (values, cumulative) in prefixes.items():
                left = cumulative[np.searchsorted(values, cuts, side="right")]
                cost = left[:, :, None] + (cumulative[-1] - left)[:, None]
                for robust in (False, True):
                    scores[k, robust] = key_arrays(cost, robust)
            for scope, keys in scopes.items():
                use = np.isin(cuts, allowed[scope])
                if not use.any():
                    continue
                for robust in (False, True):
                    losses, airs = zip(*(scores[k, robust] for k in keys))
                    value, (j, a, b) = winner(np.maximum.reduce(losses)[use], np.maximum.reduce(airs)[use])
                    tag = scope, robust, "sensor"
                    if value < best[tag][0]:
                        best[tag] = value, (f, cuts[use][j], a, b)
    return best


def run(root, seed):
    cells = {(s, w): load(root, seed, s, w) for s in STAGES for w in WORLDS}
    solutions, metrics = [], []
    for (scope, robust, kind), (value, (f, cut, a, b)) in rules(cells).items():
        tag = dict(seed=seed, scope=scope, boundary="all" if robust else "carry", method=kind)
        fitted = []
        for (stage, world), c in cells.items():
            idx = np.where(c.inputs[:, f] <= cut, a, b) if f >= 0 else np.full(len(c.day), a)
            deltas = c.delta[np.arange(len(idx)), idx].mean(axis=0)
            for j, condition in enumerate(CONDITIONS):
                d = deltas[j]
                saving = -100*d[0]/c.air_base[j]
                water = bool((d[1:] <= LIMIT[1:] + 1e-9).all())
                metrics.append(dict(**tag, stage=stage, world=world, endpoint=condition, saving_pct=saving,
                                    air=d[0], nh=d[1], do=d[2], mean_nh4=d[3], safe=water,
                                    half=water and saving >= .5-1e-9))
                if (scope == stage or scope == "joint") and (robust or j < 2):
                    fitted.append((np.r_[-saving, d[1:]] - LIMIT)/UNIT)
        verified = key_arrays(np.array(fitted), True)
        np.testing.assert_allclose(verified, value, atol=2e-10, rtol=0)
        solutions.append(dict(**tag, feature=FEATURES[f] if f >= 0 else "constant", threshold=cut,
                              left=MASKS[a], right=MASKS[b], max_violation=value[0],
                              worst_saving_pct=.5*(1-value[1]), feasible=value[0] < 1e-9))
    out = root / PROJECT / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("rules", solutions), ("metrics", metrics)):
        pd.DataFrame(table).to_csv(out / f"{name}.csv", index=False)
    table = pd.DataFrame(solutions).set_index(["scope", "method", "boundary"])
    for scope in (*STAGES, "joint"):
        for method in ("sensor", "fixed"):
            assert table.loc[scope, method, "all"].feasible <= table.loc[scope, method, "carry"].feasible
        for boundary in ("carry", "all"):
            assert table.loc[scope, "fixed", boundary].feasible <= table.loc[scope, "sensor", boundary].feasible
            assert table.loc["joint", "sensor", boundary].feasible <= table.loc[scope, "sensor", boundary].feasible
    print(seed, "recounted all selected rules on physical results", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    args = p.parse_args()
    if args.seed is None:
        for name in ("rules", "metrics"):
            table = pd.concat([pd.read_csv(args.root / PROJECT / f"s{s}" / f"{name}.csv") for s in range(10, 15)])
            table.to_csv(HERE / f"{name}.csv", index=False)
    else:
        run(args.root, args.seed)
