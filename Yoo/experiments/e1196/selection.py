"""Assess observed water quality in frozen policy nominations at matched coverage."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1182"))
import support

OUT = Path(os.environ.get("E1196_OUT", support.ROOT / "e1196"))
TABLES = Path(os.environ.get("E1196_TABLES", HERE))
METRICS = ("nh4_minutes", "do_minutes")


def match(scores, weights, target):
    mass = np.zeros_like(scores, dtype=float)
    for j, goal in enumerate(target):
        if goal <= 0:
            continue
        s = scores[:, j]
        order = np.argsort(s)
        level = s[order[np.searchsorted(weights[order].cumsum(), goal - 1e-12)]]
        under, tied = s < level, s == level
        mass[under, j] = weights[under]
        mass[tied, j] = weights[tied] * np.clip((goal - weights[under].sum()) / weights[tied].sum(), 0, 1)
    np.testing.assert_allclose(mass.sum(0), target, atol=1e-10)
    return mass


def estimate(scores, chosen, labels, weights):
    f = weights[:, None] * chosen
    target = f.sum(0)
    if target.sum() == 0:
        return np.full((5, 3), np.nan)
    rows = []
    for mass in (f, match(scores[1], weights, target), match(scores[2], weights, target)):
        risk = np.einsum("dt,dtm->m", mass, labels) / mass.sum()
        distinct = np.maximum(f - mass, 0).sum() / f.sum()
        rows.append(np.r_[risk, distinct])
    return np.array([*rows, rows[0]-rows[1], rows[0]-rows[2]])


def main():
    days, raw = support.read()
    days, raw = days[63:], raw[63:]
    with np.load(support.ROOT / "e1183/decisions.npz") as z:
        np.testing.assert_array_equal(z["days"], days)
        np.testing.assert_array_equal(z["steps"], support.TIMES)
        np.testing.assert_array_equal(z["arms"], ["feasibility","head","nh4"])
        src = list(z["sources"]).index("last")
        scores = z["scores"][:, src]
        chosen = z["cut"][0, src]
        np.testing.assert_array_equal(chosen, scores[0] <= z["thresholds"][0])
    end = support.TIMES[:, None] + np.arange(1, 13)
    obs = raw[:, end]
    labels = 15 * np.stack([(obs[..., 0] > 4).sum(2), (obs[..., 2:5].max(-1) > 2).sum(2)], -1)
    rows, result = [], {}
    for period, sl in [("early", slice(0,21)), ("late", slice(21,None))]:
        draws = np.array([estimate(scores[:,sl], chosen[sl], labels[sl], w)
                          for w in support.stats.weights(days[sl])])
        valid = np.isfinite(draws[1:,0,0])
        assert np.isfinite(draws[0]).all()
        bounds = np.percentile(draws[1:][valid], [2.5,97.5], axis=0) if valid.any() else np.full((2,5,3),np.nan)
        for j, arm in enumerate(("F","H","N","F-H","F-N")):
            for k, metric in enumerate((*METRICS,"different_fraction")):
                if k == 2 and j >= 3:
                    continue
                rows.append([period,arm,metric,draws[0,j,k],*bounds[:,j,k],int(valid.sum())])
        result[period] = dict(selected=int(chosen[sl].sum()), slots=chosen[sl].sum(0).tolist(),
            windows=int(chosen[sl].size), positive_windows=(labels[sl]>0).sum((0,1)).tolist(),
            valid=int(valid.sum()), passed=bool((bounds[1,3:,:2]<0).all()) if valid.all() else None)
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/"observed.npz",days=days,steps=support.TIMES,scores=scores,chosen=chosen,minutes=labels)
    table = pd.DataFrame(rows,columns=["period","arm","metric","point","lo","hi","valid"])
    table.to_csv(TABLES/"summary.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(result,indent=2)+"\n")
    print(table.round(5).to_string(index=False))
    print(result)


if __name__ == "__main__":
    main()
