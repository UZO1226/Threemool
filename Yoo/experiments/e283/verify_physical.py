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


def verify(results, seeds, experiments=("e281", "e283")):
    memo = {}
    directories = {
        "e281": "e281_flow_memory", "e283": "e283_water_feedback",
        "e284": "e284_prospective", "e285": "e285_reference_input",
        "e286": "e286_paired_profiles", "e287": "e287_daily_profile_costs",
        "e288": "e288_profile_allocation", "e289": "e289_profile_response",
        "e290": "e290_single_profile", "e291": "e291_common_schedule",
        "e292": "e292_calendar_coverage", "e293": "e293_initial_state_scenarios",
        "e294": "e294_paired_change", "e295": "e295_three_hour_inflow",
        "e296": "e296_terminal_value",
    }
    arms_by_experiment = {
        "e281": ("executed", "nominal"), "e283": ("executed", "cumulative", "last"),
        "e284": ("cumulative", "paired", "unconditional"), "e285": ("estimated", "both", "ammonia"),
        "e286": ("soft_actor", "hard_actor", "soft_raw", "constant"),
        "e296": ("paired_fcsrl", "paired_sensor", "frozen_reward", "during_only", "current_start"),
        "e295": ("updated_inflow", "opening_inflow", "uniform_late", "current_start"),
        "e294": ("paired_change", "current_start", "donor_start", "archived_cost"),
        "e293": ("current_start", "donor_start", "archived_cost"),
        "e292": ("weekday_0", "rotated_0", "all_84"),
        "e291": ("neighbors_common", "neighbors_average", "uniform_common", "common_oracle", "world_oracle"),
        "e290": ("wait_value", "greedy", "fixed", "clairvoyant"),
        "e289": ("agreement", "average", "pooled", "classification", "visited_day"),
        "e288": ("opportunity", "clock", "greedy", "soft_raw"),
        "e287": ("neutral_short", "neutral_day", "visited_short", "visited_day", "soft_actor"),
    }
    saved_controls = {
        ("e296", "current_start"): ("e293", "current_start"),
        ("e295", "current_start"): ("e293", "current_start"),
        **{("e294", name): ("e293", name) for name in ("current_start", "donor_start", "archived_cost")},
        ("e283", "executed"): ("e281", "executed"),
        ("e284", "cumulative"): ("e283", "cumulative"),
        ("e285", "estimated"): ("e283", "cumulative"),
        ("e289", "visited_day"): ("e287", "visited_day"),
        ("e288", "soft_raw"): ("e286", "soft_raw"),
        ("e287", "soft_actor"): ("e286", "soft_actor"),
    }
    comparisons = 0
    verdicts = 0
    for experiment in experiments:
        arms = arms_by_experiment[experiment]
        root = results / directories[experiment]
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
                        source, name = saved_controls.get((experiment, arm), (experiment, arm))
                        path = results / directories[source] / relative / f"{name}.npz"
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
                verdicts += 1
    print(f"{comparisons} reported rows and {verdicts} seed/method verdicts checked against physical trajectories")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    parser.add_argument("--experiments", nargs="+", choices=("e281", "e283", "e284", "e285", "e286", "e287", "e288", "e289", "e290", "e291", "e292", "e293", "e294", "e295", "e296"),
                        default=("e281", "e283"))
    args = parser.parse_args()
    verify(args.results, [args.seed] if args.seed is not None else list(range(10, 15)), args.experiments)
