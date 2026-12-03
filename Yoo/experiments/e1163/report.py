"""Paired symmetric decomposition of the crossed allocation experiment."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from crossed import HERE, ROOT, OUT, MODES, worlds
import sys
sys.path.insert(0, str(HERE.parent / "e1160"))
from transfer import stats, METRICS

TABLES = Path(os.getenv("E1163_TABLES", HERE))


def summarize():
    panels = []
    for fit in range(113101, 113109):
        with np.load(OUT / f"fit_{fit}.npz") as data:
            if panels:
                np.testing.assert_array_equal(days, data["day"])
            days = data["day"]
            assert data["fit"] == fit
            panel = worlds.REF.metrics(data["trace"]).reshape(2, 5, len(days), 5, 4)
            panels.append(panel.mean(axis=3))
    weights = stats.weights(days)
    means = np.einsum("bd,wkdm->bwkm", weights, np.mean(panels, axis=0))
    delta = means[:, :, 1:] - means[:, :, :1]
    delta[..., 0] *= -100 / means[:, :, :1, 0]
    rule = delta.reshape(len(weights), 2, 2, 2, 4)
    lock = json.loads((HERE.parent / "e1161/locked.json").read_text())
    common = min(lock[a]["partial"] for a in ("F", "H"))
    rows, cells = [], []
    verdict = {}
    for name, x in [("F", rule[:, :, 0]), ("H", rule[:, :, 1]),
                    ("F_minus_H_common", common*(rule[:, :, 0]-rule[:, :, 1]))]:
        env = (x[:, 1]-x[:, 0]).mean(axis=1)
        timing = (x[:, :, 1]-x[:, :, 0]).mean(axis=1)
        total = x[:, 1, 1]-x[:, 0, 0]
        np.testing.assert_allclose(env+timing, total, atol=1e-12)
        effects = {"allocation":env, "timing":timing, "total":total, "allocation_minus_timing":env-timing,
                   "interaction": (x[:, 1, 1]-x[:, 0, 1])-(x[:, 1, 0]-x[:, 0, 0])}
        for k, metric in enumerate(METRICS):
            for effect, v in effects.items():
                rows.append([name, metric, effect, *stats.summary(v[:, k])])
            for w, mode in enumerate(MODES):
                for s, origin in enumerate(MODES):
                    cells.append([name, metric, mode, origin, *stats.summary(x[:, w, s, k])])
        if name == "F":
            gap = env[1:, 1]-timing[1:, 1]
            alloc = min(np.quantile(env[1:, 1], .025), np.quantile(gap, .025)) > 0
            schedule = min(np.quantile(timing[1:, 1], .025), np.quantile(-gap, .025)) > 0
            verdict["F_mean_nh4"] = "allocation" if alloc else "timing" if schedule else "unresolved"
    TABLES.mkdir(exist_ok=True, parents=True)
    tail = ["point", "lo", "hi", "draws"]
    pd.DataFrame(rows, columns=["rule","metric","effect",*tail]).to_csv(TABLES/"effects.csv", index=False)
    pd.DataFrame(cells, columns=["rule","metric","world","schedule",*tail]).to_csv(TABLES/"cells.csv", index=False)
    (TABLES/"verdict.json").write_text(json.dumps(verdict, indent=2)+"\n")


if __name__ == "__main__":
    summarize()
