"""Bound changes to the remaining commands on the price controller's reached states."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e560 import components
from e562 import prices

rp = prices.rp
PROJECT = "e563_price_reached_bounds"


def reached(case, menu, decisions, world, metrics):
    days, members, codes = case[:3]
    rows = np.arange(len(days))
    complete = list(zip(days, members))
    log = decisions.query("world==@world").set_index(["day", "member"])
    assert log.index.is_unique and set(log.index) <= set(complete)
    log = log.reindex(complete, fill_value=0)
    chosen = log.replan.to_numpy(int)
    np.testing.assert_array_equal(chosen // 3, log.at60.to_numpy(int) // 3)
    np.testing.assert_array_equal(chosen // 9, log.plan.to_numpy(int) // 9)
    actual = menu[chosen, rows]
    ref = metrics.query("world==@world").set_index("end")
    for end in (95, 120):
        off = rp.first.measure(case[6][:, :end])
        diff = (rp.first.measure(case[5][actual, rows, :end]) - off).mean(0)
        np.testing.assert_allclose(np.r_[-100*diff[0]/off[:, 0].mean(), diff],
            ref.loc[end, ["saving", "air", "nh", "do", "mean_nh"]].to_numpy(float), atol=1e-8, rtol=0)
    groups = [actual[None]]
    for width, offset in ((3, 2), (9, 1), (36, 0)):
        options = menu[width*(chosen//width) + np.arange(width)[:, None], rows]
        before = np.arange(120) < np.where(codes, 15+6*((codes-1)//3)+offset, 120)[:, None]
        original = case[5][actual, rows][before]
        for route in options:
            np.testing.assert_array_equal(case[5][route, rows][before], original)
        groups.append(np.vstack([groups[-1], options]))
    return groups


def run(root, seed):
    study = rp.first.pi.HistoricalStudy(seed, root/rp.first.PROJECT)
    data = root/prices.PROJECT/f"s{seed}"
    logged = pd.read_csv(data/"decisions.csv").query("method=='guarded'")
    results = pd.read_csv(data/"metrics.csv").query("method=='guarded'")
    previous = pd.read_csv(HERE.parent/"e546"/"bounds.csv").query("seed==@seed and limit=='all'")
    records = []
    for stage in ("fit", "check"):
        cells = [rp.available.add_direction(root, study, seed, stage, w) for w in rp.WORLDS]
        cases, menus, _ = zip(*cells)
        for i in range(3):
            np.testing.assert_array_equal(cases[0][i], cases[1][i])
        logs = logged.query("stage==@stage")
        metrics = results.query("stage==@stage")
        groups = [reached(c, m, logs, w, metrics) for c, m, w in zip(cases, menus, rp.WORLDS)]
        last = np.full(2, -np.inf)
        for label, arms in zip(("actual", "at75", "from60", "from45"), zip(*groups)):
            values = np.array(components.bound(cases, arms))
            assert (last <= values+2e-7).all()
            last = values
            if label == "actual":
                value = metrics.saving.min() if metrics.water.all() else -np.inf
                np.testing.assert_allclose(values, value, atol=2e-7, rtol=0)
            if label == "from45":
                ref = previous.query("stage==@stage")
                value = ref.saving.min() if ref.water.all() else -np.inf
                np.testing.assert_allclose(values[1], value, atol=2e-7, rtol=0)
            for scope, v in zip(("shared", "independent"), values):
                records.append(dict(seed=seed, stage=stage, scope=scope, choice=label,
                                    water=np.isfinite(v), saving=v if np.isfinite(v) else np.nan,
                                    half=v >= .5-1e-8))
        print(seed, stage, "prefixes, existing controls and independent upper bound verified", flush=True)
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(dest/"bounds.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    args = parser.parse_args()
    if args.seed is not None:
        run(args.root, args.seed)
    else:
        pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/"bounds.csv") for s in range(10, 15)]).to_csv(HERE/"bounds.csv", index=False)
