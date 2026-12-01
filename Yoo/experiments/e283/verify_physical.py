"""Check the reported air, water and joint decisions directly from archived physical trajectories."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


STAGES = ("fit", "check", "early", "late")
WORLDS = ("raw", "refit")
VALUES = ["air", "nh", "do", "mean_nh4", "saving_pct"]


def physical(path, stage):
    with np.load(path) as archive:
        day = archive["day"]
        member = archive["member"]
        dates, members = np.unique(day), np.unique(member)
        development = stage in ("early", "late")
        days = 40 if development else 12
        assert len(dates) == days
        np.testing.assert_array_equal(members, np.arange(5))
        keys = pd.MultiIndex.from_arrays([day, member], names=["day", "member"])
        expected = pd.MultiIndex.from_product([dates, members], names=keys.names)
        pd.testing.assert_index_equal(keys.sort_values(), expected)
        selected = np.ones(len(day), dtype=bool)
        if development:
            start = "2021-09-11" if stage == "early" else "2021-10-21"
            end = "2021-09-30" if stage == "early" else "2021-11-09"
            selected = (day >= start) & (day <= end)
            np.testing.assert_array_equal(np.unique(day[selected]), pd.date_range(start, end).strftime("%Y-%m-%d"))
        water = archive["nh4"]
        oxygen = archive["max_do"]
        flow = archive["air"]
        for trace in (water, oxygen, flow):
            assert trace.shape == (len(keys), 95) and np.isfinite(trace).all()
        # Every scored date has five members and 95 intervals of the same duration.
        volume = .25 * flow[selected].sum() / selected.sum()
        nh_time = 15 * np.count_nonzero(water[selected] > 4.) / selected.sum()
        do_time = 15 * np.count_nonzero(oxygen[selected] > 2.) / selected.sum()
        return keys, np.array([volume, nh_time, do_time, water[selected].mean()])


def verify(results, seeds):
    memo = {}
    methods = (("e281_flow_memory", ("executed", "nominal")),
               ("e283_water_feedback", ("executed", "cumulative", "last")))
    comparisons = 0
    for experiment, arms in methods:
        root = results / experiment
        table_dir = root / f"s{seeds[0]}" if len(seeds) == 1 else root
        metrics = pd.read_csv(table_dir / "metrics.csv").set_index(["seed", "stage", "world", "method"])
        assert len(metrics) == len(seeds) * 8 * len(arms) and metrics.index.is_unique
        verdict = pd.read_csv(table_dir / "verdict.csv").set_index(["seed", "method"])
        assert len(verdict) == len(seeds) * len(arms) and verdict.index.is_unique
        for seed in seeds:
            decisions = {arm: [] for arm in arms}
            for stage in STAGES:
                for world in WORLDS:
                    relative = Path(f"s{seed}") / stage / world
                    base = results / "e281_flow_memory" / relative / "baseline.npz"
                    if base not in memo:
                        memo[base] = physical(base, stage)
                    base_keys, baseline = memo[base]
                    for arm in arms:
                        folder = "e281_flow_memory" if arm in ("executed", "nominal") else "e283_water_feedback"
                        path = results / folder / relative / f"{arm}.npz"
                        if path not in memo:
                            memo[path] = physical(path, stage)
                        keys, actual = memo[path]
                        pd.testing.assert_index_equal(keys, base_keys)
                        delta = actual - baseline
                        saving = 100 * (1 - actual[0] / baseline[0])
                        row = metrics.loc[(seed, stage, world, arm)]
                        np.testing.assert_allclose(row[VALUES].to_numpy(float), [*delta, saving], rtol=0, atol=1e-9)
                        historical = stage in ("fit", "check")
                        air_pass = saving > 0 if historical else saving >= .5
                        basic = air_pass and delta[1] <= 0 and delta[2] <= 0
                        strong = basic and delta[3] <= .05
                        assert (row.basic, row.strong) == (basic, strong)
                        decisions[arm].append((historical, basic, strong))
                        comparisons += 1
            for arm, items in decisions.items():
                admitted = all(strong for past, _, strong in items if past)
                basic = all(value for past, value, _ in items if not past)
                strong = all(value for past, _, value in items if not past)
                row = verdict.loc[(seed, arm)]
                expected = (admitted, basic, strong, admitted and basic, admitted and strong)
                assert tuple(row[["admitted", "basic", "strong", "admitted_basic", "admitted_strong"]]) == expected
    print(f"{comparisons} reported rows and {len(seeds)*5} seed/method verdicts checked against physical trajectories")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    args = parser.parse_args()
    verify(args.results, [args.seed] if args.seed is not None else list(range(10, 15)))
