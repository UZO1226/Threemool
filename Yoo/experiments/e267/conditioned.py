"""Train a distinct action head for each known dynamics model, with the fixed e265 candidates."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e265"))
from poll import AXES, COORDS, TOL, WORLDS, HistoricalStudy, choose, link_completed, save_complete
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e264.report import read_scores


def select_one(measured):
    diff = measured - measured[0]
    gain = -100 * diff[:, 0] / measured[0, 0]
    feasible = (diff[:, 1:] <= TOL).all(axis=1)
    selected = np.flatnonzero(feasible & (gain >= gain[feasible].max() - 1e-8))[0]
    old, _, _ = choose(np.repeat(measured[:, None, :], 2, axis=1))
    assert old == selected
    return selected, gain, diff


def fit(original, direct):
    rows = []
    for seed in range(10, 15):
        saved = pd.read_csv(direct / f"s{seed}/candidates.csv")
        for world in WORLDS:
            measured = np.stack([read_scores(original / f"s{seed}", "fit", world, theta).mean().values
                                 for theta in AXES])
            idx, gain, diff = select_one(measured)
            archived = saved.loc[saved.world == world].set_index(COORDS)
            for k, theta in enumerate(AXES):
                old = archived.loc[tuple(theta)]
                np.testing.assert_allclose([old.saving_pct, old.nh, old.do], [gain[k], *diff[k, 1:]],
                                           atol=1e-7, rtol=0)
            rows.append(dict(seed=seed, world=world, axis=idx, **dict(zip(COORDS, AXES[idx])),
                             saving_pct=gain[idx], nh=diff[idx, 1], do=diff[idx, 2]))
    return pd.DataFrame(rows)


def gate(selections, out, stage):
    possible = selections.assign(nonzero=selections[COORDS].ne(0).any(axis=1)).pivot(
        index="seed", columns="world", values="nonzero")
    assert possible.shape == (5, 2) and not possible.isna().any().any()
    possible["possible_joint"] = possible.all(axis=1)
    save_complete(possible.reset_index(), out / f"{stage}_gate.csv")
    n = int(possible.possible_joint.sum())
    print(stage, "maximum possible joint passes", n, "/5", flush=True)
    return n >= 4


def run(original, direct, out):
    out.mkdir(exist_ok=True, parents=True)
    initial = fit(original, direct)
    save_complete(initial, out / "fit.csv")
    if not gate(initial, out, "fit"):
        return
    retained, attempts = [], []
    for seed, rules in initial.groupby("seed"):
        study = HistoricalStudy(seed, out)
        for source in (original, direct):
            link_completed(source / f"s{seed}", study.out, "check")
        for row in rules.itertuples():
            base = study.run("check", AXES[0], row.world)
            chosen = AXES[0]
            for scale in ((1., .5, .25) if row.axis else ()):
                candidate = AXES[row.axis] * scale
                delta = (study.run("check", candidate, row.world) - base).mean(axis=0)
                passed = delta[0] < 0 and max(delta[1:]) <= TOL
                attempts.append(dict(seed=seed, world=row.world, scale=scale, air=delta[0], nh=delta[1],
                                     do=delta[2], accepted=passed))
                if passed:
                    chosen = candidate
                    break
            retained.append(dict(seed=seed, world=row.world, **dict(zip(COORDS, chosen))))
    weights = pd.DataFrame(retained)
    save_complete(weights, out / "weights.csv")
    save_complete(pd.DataFrame(attempts), out / "backtracking.csv")
    if not gate(weights, out, "check"):
        return
    scores = []
    for seed, rules in weights.groupby("seed"):
        study = HistoricalStudy(seed, out)
        for period in ("early", "late"):
            link_completed(original / f"s{seed}", study.out, period)
            for row in rules.itertuples():
                chosen = np.array([row.bias, row.pc1, row.pc2])
                study.run(period, chosen, row.world)
                base = read_scores(study.out, period, row.world, AXES[0])
                new = read_scores(study.out, period, row.world, chosen)
                pd.testing.assert_index_equal(base.index, new.index)
                delta = (new - base).mean()
                saving = -100 * delta.air / base.air.mean()
                if not chosen.any():
                    np.testing.assert_array_equal(delta, np.zeros(3))
                scores.append(dict(seed=seed, world=row.world, period=period, air=delta.air, nh=delta.nh,
                                   do=delta.do, saving_pct=saving, passed=saving >= .5 and max(delta.nh, delta.do) <= TOL))
    scores = pd.DataFrame(scores)
    save_complete(scores, out / "metrics.csv")
    print(scores.groupby("seed").passed.all())


def toy():
    first = np.tile([100., 2., 3.], (7, 1))
    first[1, 0] -= 5
    first[2, 0] -= 5
    assert select_one(first)[0] == 1
    second = first.copy()
    second[1, 1] += 1
    assert select_one(second)[0] == 2
    second[2, 2] += 1
    assert select_one(second)[0] == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("toy", "run"))
    parser.add_argument("original", type=Path)
    parser.add_argument("direct", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.stage == "toy":
        toy()
    else:
        run(args.original, args.direct, args.out)
