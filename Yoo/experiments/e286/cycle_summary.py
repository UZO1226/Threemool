"""Summarize the three experiments under the same physical and seed-level gates."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


EXPERIMENTS = {
    "e284_prospective": ("cumulative", "paired", "unconditional"),
    "e285_reference_input": ("estimated", "both", "ammonia"),
    "e286_paired_profiles": ("soft_actor", "hard_actor", "soft_raw", "constant"),
}
KEYS = ["seed", "stage", "world"]
VALUES = ["air", "nh", "do", "mean_nh4", "saving_pct"]


def summarize(root, seeds):
    coordinates = pd.MultiIndex.from_product([seeds, ["check", "early", "fit", "late"], ["raw", "refit"]], names=KEYS)
    comparison = None
    rows = []
    for project, methods in EXPERIMENTS.items():
        # During an experiment only completed per-seed reports can enter this comparison.
        metrics = pd.concat([pd.read_csv(root/project/f"s{s}/metrics.csv") for s in seeds])
        verdict = pd.concat([pd.read_csv(root/project/f"s{s}/verdict.csv") for s in seeds])
        assert set(metrics.method) == set(verdict.method) == set(methods)
        for method in methods:
            m = metrics[metrics.method == method].set_index(KEYS).sort_index()
            pd.testing.assert_index_equal(m.index, coordinates)
            if method == "cumulative":
                comparison = m[VALUES + ["basic", "strong"]]
            if method == "estimated":
                pd.testing.assert_frame_equal(m[comparison.columns], comparison, check_exact=True)
            stage = m.index.get_level_values("stage")
            dev = stage.isin(["early", "late"])
            air = np.where(dev, m.saving_pct >= .5, m.saving_pct > 0)
            water = (m.nh <= 0) & (m["do"] <= 0) & (m.mean_nh4 <= .05)
            np.testing.assert_array_equal(air & water, m.strong)
            past = m.strong[~dev].groupby(level="seed").all()
            joint_dev = m.strong[dev].groupby(level="seed").all()
            v = verdict[verdict.method == method].set_index("seed").sort_index()
            pd.testing.assert_index_equal(v.index, pd.Index(seeds, name="seed"))
            np.testing.assert_array_equal(past, v.admitted)
            np.testing.assert_array_equal(joint_dev, v.strong)
            np.testing.assert_array_equal(past & joint_dev, v.admitted_strong)
            met = m.strong[dev]
            previous = comparison.strong[dev]
            rows.append(dict(experiment=project[:4], method=method, seeds=len(seeds), historical_admitted=v.admitted.sum(),
                             development_air_only=int((dev & air & ~water).sum()),
                             development_water_only=int((dev & ~air & water).sum()),
                             development_neither=int((dev & ~air & ~water).sum()),
                             development_both=met.sum(), development_cells=len(met),
                             september=m.loc[stage == "early", "strong"].sum(),
                             october_november=m.loc[stage == "late", "strong"].sum(),
                             gained_vs_cumulative=(met & ~previous).sum(),
                             lost_vs_cumulative=(~met & previous).sum(),
                             all_development=v.strong.sum(), past_and_development=v.admitted_strong.sum()))
    out = pd.DataFrame(rows)
    subtotal = out[["development_air_only","development_water_only","development_neither","development_both"]].sum(axis=1)
    np.testing.assert_array_equal(subtotal, out.development_cells)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    args = p.parse_args()
    seeds = [args.seed] if args.seed is not None else list(range(10,15))
    print(summarize(args.root, seeds).to_csv(index=False), end="")
