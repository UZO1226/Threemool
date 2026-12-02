"""Fit end-of-intervention volume readouts relative to a matched daily reference schedule."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e296"))
from branches import HistoricalStudy, PROJECT as VALUE, WORLDS, library, publish
from terminal_value import differences, fit_linear
from prescribe import objective
from verify_common import choose

PROJECT = "e297_schedule_difference"
WIDTHS = {"fcsrl":75, "sensor":11}
REFERENCES = ("best", "neutral")


def design_matrix(x, target, anchors):
    n, slots, actions, width = x.shape
    assert (slots, actions) == (7, 3) and target.shape == (n, 7, 3)
    assert anchors.shape == (n,) and ((anchors >= 0) & (anchors < 22)).all()
    scale = np.sqrt(np.mean(x*x, axis=(0,2)))
    scale[scale == 0] = 1.
    dense = np.zeros((n, 22, slots*width))
    for slot in range(slots):
        dense[:, 1+3*slot:4+3*slot, slot*width:(slot+1)*width] = x[:,slot] / scale[slot]
    values = np.column_stack((np.zeros(n), target.reshape(n,21)))
    rows = np.arange(n)
    keep = np.arange(22) != anchors[:, None]
    contrasts = (dense - dense[rows, anchors][:,None])[keep]
    responses = (values - values[rows, anchors, None])[keep]
    return contrasts, responses, scale


def fit(x, target, anchors, verify=False):
    matrix, y, scale = design_matrix(x, target, anchors)
    penalty = len(y) * .01 / 7
    system = matrix.T @ matrix
    system.flat[::len(system)+1] += penalty
    coef = solve(system, matrix.T @ y, assume_a="pos")
    np.testing.assert_allclose((matrix.T @ (matrix @ coef-y) + penalty*coef)/len(y), 0., rtol=0, atol=1e-8)
    weights = coef.reshape(scale.shape) / scale
    if verify:
        design = np.vstack((matrix, np.sqrt(penalty)*np.eye(len(coef))))
        independent = np.linalg.lstsq(design, np.r_[y, np.zeros(len(coef))], rcond=None)[0]
        np.testing.assert_allclose(independent, coef, rtol=1e-8, atol=1e-7)
        if not anchors.any():
            np.testing.assert_allclose(weights, fit_linear(x,target), rtol=1e-8, atol=1e-7)
    return weights


def training_data(root, study, days):
    all_features, all_targets, all_costs, all_volumes = [], [], [], []
    for world in WORLDS:
        features, targets, costs, volumes = [], [], [], []
        archive = root / "e292_calendar_coverage" / f"s{study.seed}" / "training" / world
        for day in days:
            with np.load(study.out/"history"/world/f"{day}.npz") as short, np.load(archive/f"{day}.npz") as full:
                assert short["day"].item() == full["day"].item() == day
                np.testing.assert_array_equal(short["member"], np.arange(5))
                np.testing.assert_array_equal(short["member"], full["member"])
                np.testing.assert_allclose((short["tail"]+short["during"]).reshape(5,21),
                                           full["outcomes"][:,1:,0], atol=1e-9, rtol=0)
                features.append(differences(study.agent, short["terminal"])[0].mean(axis=0))
                targets.append(short["tail"].mean(axis=0))
                costs.append(full["outcomes"].mean(axis=0))
                volumes.append(full["volume"].mean())
        all_features.append(features)
        all_targets.append(targets)
        all_costs.append(costs)
        all_volumes.append(volumes)
    cost, volume = np.array(all_costs), np.array(all_volumes)
    assert cost.shape == (2,84,22,4) and (volume >= 0).all()
    anchor = objective(cost, volume)
    np.testing.assert_array_equal(anchor, [choose(cost, volume, [i], False) for i in range(len(days))])
    return np.array(all_features), np.array(all_targets), anchor


def prepare(root, seed, probe=False):
    study = HistoricalStudy(seed, root/VALUE)
    model, _ = library(root, study)
    days = model["day"]
    folder = root/PROJECT/f"s{seed}"/"models"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/".fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        x, y, best = training_data(root, study, days)
        omitted = study.dates["fit"][:1] if probe else [*study.dates["fit"], "external"]
        for day in omitted:
            used = days != day
            assert used.sum() == (84 if day == "external" else 83)
            fitted = {}
            for ref in REFERENCES:
                anchors = best[used] if ref == "best" else np.zeros(used.sum(), dtype=int)
                for rep,width in WIDTHS.items():
                    fitted[f"{ref}_{rep}"] = np.stack([
                        fit(x[w,used,...,:width], y[w,used], anchors, verify=probe)
                        for w in range(len(WORLDS))])
            path = folder/f"{day}.npz"
            content = dict(days=days[used], best=best[used], **fitted)
            if path.exists():
                with np.load(path) as saved:
                    for key,value in content.items():
                        np.testing.assert_array_equal(value,saved[key])
            else:
                publish(path, **content)
            print(seed, day, used.sum(), "training dates verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=range(10,15))
    p.add_argument("--probe", action="store_true")
    a = p.parse_args()
    prepare(a.root, a.seed, a.probe)
