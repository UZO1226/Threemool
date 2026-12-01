"""Select an observed feasible FCSRL head update under the same budget as e264."""
import argparse
import fcntl
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e264"))
from head import HistoricalStudy, ROOT, WORLDS, TOL, save_complete

AXES = np.vstack([np.zeros(3), np.eye(3), -np.eye(3)])
COORDS = ["bias", "pc1", "pc2"]


def choose(measured):
    delta = measured - measured[0]
    gain = -100 * delta[:, :, 0] / measured[0, :, 0]
    feasible = delta[:, :, 1:].max(axis=(1, 2)) <= TOL
    robust = gain.min(axis=1)
    best = np.flatnonzero(feasible & (robust >= robust[feasible].max() - 1e-8))[0]
    return best, gain, feasible


def check():
    x = np.broadcast_to(np.array([100., 10., 10.]), (7, 2, 3)).copy()
    x[1, :, 0] -= 8
    x[1, 1, 1] += 2
    x[2, :, 0] -= 3
    x[3, :, 0] -= 3
    x[4, 0, 0] -= 6
    x[4, 1, 0] -= 2
    assert choose(x)[0] == 2
    x[1:, :, 2] += 1
    assert choose(x)[0] == 0


def link_completed(source, target, stage):
    # e264 atomically publishes complete arrays. The simulator checks their dates and exact coordinates.
    for world in WORLDS:
        dest = target / stage / world
        dest.mkdir(exist_ok=True, parents=True)
        for path in (source / stage / world).glob("*.npz"):
            link = dest / path.name
            if not link.exists():
                link.hardlink_to(path)


def reuse_original(study, period, world):
    """Convert a verified unmodified closed-loop recording to the daily outcome cache."""
    folder = study.out / period / world
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / ("_".join(v.hex() for v in np.zeros(3)) + ".npz")
    if target.exists():
        return
    path = (ROOT / "e201" / world / f"p108_s{study.seed}/shield_actor_1000.npz" if period == "early"
            else ROOT / "e260_cross/c108_p108" / world / f"s{study.seed}_1000.npz")
    with np.load(path) as record:
        dates, members = record["day"], record["member"]
        grid = pd.MultiIndex.from_product([study.dates[period], range(5)])
        actual = pd.MultiIndex.from_arrays((dates, members))
        assert actual.equals(grid)
        air, nh, do = (record[k] for k in ("air", "nh4", "max_do"))
        assert air.shape == nh.shape == do.shape == (200, 95)
        outcomes = np.zeros((len(dates), 3))
        for t in range(95):
            outcomes += np.column_stack([.25 * air[:, t], 15 * (nh[:, t] > 4), 15 * (do[:, t] > 2)])
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, theta=np.zeros(3), day=dates, member=members, outcomes=outcomes)
    tmp.replace(target)


def train(study, earlier):
    link_completed(earlier, study.out, "fit")
    link_completed(earlier, study.out, "check")
    measured = np.stack([study.score("fit", axis) for axis in AXES])
    selected, gains, eligible = choose(measured)
    initial = AXES[selected]
    # Derive the central approximation from the same six candidates, without fitting e264 again.
    linear = (measured[1:4] - measured[4:]) / 2
    linear_delta = np.concatenate([np.zeros_like(measured[:1]), linear, -linear])
    facts = []
    for i, w in product(range(len(AXES)), range(2)):
        delta = measured[i, w] - measured[0, w]
        predicted = linear_delta[i, w]
        facts.append(dict(world=WORLDS[w], **dict(zip(COORDS, AXES[i])), saving_pct=gains[i, w],
                          nh=delta[1], do=delta[2], predicted_nh=predicted[1], predicted_do=predicted[2],
                          feasible_both=eligible[i], selected=i == selected))
    save_complete(pd.DataFrame(facts), study.out / "candidates.csv")
    applied = np.zeros(3)
    records = []
    if selected:
        base = study.score("check", np.zeros(3))
        for scale in (1., .5, .25):
            delta = study.score("check", scale * initial) - base
            valid = (delta[:, 0] < 0).all() and delta[:, 1:].max() <= TOL
            for w, row in zip(WORLDS, delta):
                records.append(dict(scale=scale, world=w, air=row[0], nh=row[1], do=row[2], accepted=valid))
            if valid:
                applied = scale * initial
                break
    save_complete(pd.DataFrame(records, columns=["scale", "world", "air", "nh", "do", "accepted"]),
                  study.out / "backtracking.csv")
    save_complete(pd.DataFrame([dict(method="direct", **dict(zip(COORDS, applied)),
                                     **dict(zip(("initial_bias", "initial_pc1", "initial_pc2"), initial)))]),
                  study.out / "weights.csv")


def reports(out, previous):
    tables, candidates, selections = [], [], []
    for seed in range(10, 15):
        here, before = out / f"s{seed}", previous / f"s{seed}"
        direct = pd.read_csv(here / "metrics.csv")
        gradient = pd.read_csv(before / "metrics.csv").query("method == 'separate'")
        comparison = direct.merge(gradient, on=["seed", "period", "world"], suffixes=("_direct", "_gradient"),
                                  validate="one_to_one")
        assert len(comparison) == 4
        direct_weights = pd.read_csv(here / "weights.csv", float_precision="round_trip")
        selections.append(direct_weights.assign(seed=seed))
        d = direct_weights[COORDS].iloc[0]
        grad = pd.read_csv(before / "weights.csv", float_precision="round_trip")
        same = np.array_equal(d, grad.query("method == 'separate'")[COORDS].iloc[0])
        if same:
            for metric in ("air", "nh", "do", "saving_pct"):
                np.testing.assert_array_equal(comparison[metric + "_direct"], comparison[metric + "_gradient"])
        tables.append(comparison.assign(same_weights=same))
        candidates.append(pd.read_csv(here / "candidates.csv").assign(seed=seed))
    table = pd.concat(tables, ignore_index=True)
    v = table.groupby("seed")[["passed_direct", "passed_gradient"]].all()
    v["direct_only"] = v.passed_direct & ~v.passed_gradient
    v["gradient_only"] = ~v.passed_direct & v.passed_gradient
    save_complete(pd.concat(selections, ignore_index=True), out / "weights.csv")
    save_complete(table, out / "comparison.csv")
    save_complete(v.reset_index(), out / "verdict.csv")
    save_complete(pd.concat(candidates, ignore_index=True), out / "candidates.csv")
    print(v)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("check", "learn", "evaluate", "report"))
    parser.add_argument("previous", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int, choices=range(10, 15), nargs="?")
    args = parser.parse_args()
    if args.task == "check":
        check()
    elif args.task == "report":
        reports(args.out, args.previous)
    else:
        if args.seed is None:
            parser.error("a seed is needed for this task")
        folder = args.out / f"s{args.seed}"
        folder.mkdir(exist_ok=True, parents=True)
        complete = folder / ("weights.csv" if args.task == "learn" else "metrics.csv")
        with (folder / f".{args.task}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not complete.is_file():
                study = HistoricalStudy(args.seed, args.out)
                prev = args.previous / f"s{args.seed}"
                if args.task == "learn":
                    train(study, prev)
                else:
                    for stage in ("early", "late"):
                        link_completed(prev, study.out, stage)
                        for world in WORLDS:
                            reuse_original(study, stage, world)
                    study.evaluate()
