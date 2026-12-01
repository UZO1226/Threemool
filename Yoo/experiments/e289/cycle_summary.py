"""Tabulate each registered method against its parent or matched control for the twelfth review."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


CONTROL = {
    "e287_daily_profile_costs": {"visited_day": "visited_short", "visited_short": "neutral_short",
                                 "neutral_day": "neutral_short", "neutral_short": "soft_actor",
                                 "soft_actor": "soft_actor"},
    "e288_profile_allocation": {"opportunity": "greedy", "clock": "greedy", "greedy": "soft_raw",
                               "soft_raw": "soft_raw"},
    "e289_profile_response": {"agreement": "average", "average": "pooled", "pooled": "classification",
                              "classification": "visited_day", "visited_day": "visited_day"},
}


def summarize(root, seeds, controls=CONTROL):
    keys = ["seed", "stage", "world"]
    expected = pd.MultiIndex.from_product([seeds, ["check", "early", "fit", "late"], ["raw", "refit"]], names=keys)
    rows = []
    for experiment, pairs in controls.items():
        folder = root / experiment
        metrics = pd.concat([pd.read_csv(folder / f"s{s}/metrics.csv") for s in seeds])
        verdict = pd.concat([pd.read_csv(folder / f"s{s}/verdict.csv") for s in seeds])
        assert set(metrics.method) == set(verdict.method) == set(pairs)
        indexed = {method: metrics.loc[metrics.method.eq(method)].set_index(keys).sort_index() for method in pairs}
        for method, comparator in pairs.items():
            m = indexed[method]
            pd.testing.assert_index_equal(m.index, expected)
            stage = expected.get_level_values("stage")
            dev = stage.isin(["early", "late"])
            water = (m.nh <= 0) & (m["do"] <= 0) & (m.mean_nh4 <= .05)
            air = np.where(dev, m.saving_pct >= .5, m.saving_pct > 0)
            np.testing.assert_array_equal(air & water, m.strong)
            met, ref = m.strong[dev], indexed[comparator].strong[dev]
            past = m.strong[~dev].groupby(level="seed").all()
            periods = met.groupby(level="seed").all()
            v = verdict[verdict.method.eq(method)].set_index("seed").sort_index()
            pd.testing.assert_index_equal(v.index, pd.Index(seeds, name="seed"))
            for flag, col in ((past, "admitted"), (periods, "strong"), (past & periods, "admitted_strong")):
                np.testing.assert_array_equal(flag, v[col])
            rows.append(dict(experiment=experiment[:4], method=method, comparator=comparator, seeds=len(seeds),
                             historical_admitted=past.sum(), september=m.strong[stage == "early"].sum(),
                             october_november=m.strong[stage == "late"].sum(), development_both=met.sum(),
                             development_cells=len(met), air_only=int((dev & air & ~water).sum()),
                             water_only=int((dev & ~air & water).sum()), neither=int((dev & ~air & ~water).sum()),
                             gained_vs_comparator=(met & ~ref).sum(), lost_vs_comparator=(~met & ref).sum(),
                             all_development=periods.sum(), past_and_development=(past & periods).sum()))
    summary = pd.DataFrame(rows)
    np.testing.assert_array_equal(summary[["development_both", "air_only", "water_only", "neither"]].sum(axis=1),
                                  summary.development_cells)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", choices=range(10, 15), default=range(10, 15))
    args = p.parse_args()
    print(summarize(args.root, args.seeds).to_csv(index=False), end="")
