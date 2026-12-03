"""Calibrate three one-sided bounds chronologically, then score on later dates."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1160"))
from transfer import ROOT, stats

OUT = Path(os.environ.get("E1193_OUT", ROOT / "e1193"))
TABLES = Path(os.environ.get("E1193_TABLES", HERE))
MODES = ("fixed", "scaled", "persistence")
LEVEL = .90


def inputs(period):
    with np.load(ROOT / "e1192/envelope.npz") as z:
        days = z[period + "_days"]
        cube = z[period + "_pred"][..., 0]
        truth = z[period + "_truth"][:, 0].astype(float)
    stage = {"early": "held", "late": "dev_raw"}[period]
    with np.load(ROOT / f"e1170/{stage}_113101.npz") as z:
        keep = np.isin(z["day"], days)
        np.testing.assert_array_equal(z["day"][keep], days)
        noon = z["truth"][keep, 48, 0].astype(float)
    mean = cube.mean((0, 2))
    sd = cube.std((0, 2))
    center = np.stack([mean, mean, noon])
    scale = np.stack([np.ones_like(sd), np.maximum(sd, .01), np.ones_like(sd)])
    return days, truth, center, scale


def calibrate():
    days, y, center, scale = inputs("early")
    rank = int(np.ceil((len(days) + 1) * LEVEL))
    assert len(days) == 21 and rank == 20
    score = (y - center) / scale
    coefficients = np.sort(score, axis=1)[:, rank - 1]
    lock = dict(rank=rank, last=str(days[-1]), coefficients=dict(zip(MODES, coefficients)))
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "locked.json").write_text(json.dumps(lock, indent=2) + "\n")
    print(lock)


def evaluate():
    lock = json.loads((OUT / "locked.json").read_text())
    days, y, center, scale = inputs("late")
    assert lock["last"] < days[0] and len(days) == 20
    coeff = np.array([lock["coefficients"][name] for name in MODES])
    upper = center + scale * coeff[:, None]
    error = y - upper
    losses = np.maximum(LEVEL*error, (LEVEL - 1)*error)
    weights = stats.weights(days)
    rows = []
    for i, mode in enumerate(MODES):
        curve = weights @ (losses[i] - losses[0])
        lo, hi = np.quantile(curve[1:], [.025, .975])
        rows.append([mode, coeff[i], int((error[i] <= 0).sum()), len(days),
                     upper[i].mean(), losses[i].mean(), curve[0], lo, hi])
    table = pd.DataFrame(rows, columns=["mode", "coefficient", "covered", "days", "mean_upper",
                         "mean_loss", "minus_fixed", "lo", "hi"]).set_index("mode")
    primary = table.loc["scaled"]
    coverage = bool(primary.covered >= 18)
    score = bool(primary.hi < 0)
    result = dict(scaled_coverage_reached=coverage, scaled_loss_lower=score, passed=coverage and score)
    TABLES.mkdir(exist_ok=True, parents=True)
    table.to_csv(TABLES / "summary.csv")
    (TABLES / "verdict.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(OUT / "evaluation.npz", days=days, y=y, upper=upper, losses=losses)
    print(table.to_string())
    print(result)


if __name__ == "__main__":
    {"calibrate": calibrate, "evaluate": evaluate}[sys.argv[1]]()
