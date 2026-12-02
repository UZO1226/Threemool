"""Replay the first four already committed fit mornings in the original 60-row batch."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_adjusted import CONTROLS, METHOD, PROJECT, PARENT, WORLDS, HistoricalStudy
from prescribe import DailySchedule, evaluate, exercise_code, park
from profile_results import save_complete


def measures(trace, keep):
    flow = trace["air"][keep]
    ammonia = trace["nh4"][keep]
    oxygen = trace["max_do"][keep]
    assert flow.shape == ammonia.shape == oxygen.shape == (5, 95)
    return np.array([.25 * flow.sum(axis=1).mean(), 15 * (ammonia > 4).sum(axis=1).mean(),
                     15 * (oxygen > 2).sum(axis=1).mean(), ammonia.mean()])


def check(root, seed, compare_full):
    study = HistoricalStudy(seed, root / PROJECT)
    methods = (METHOD, *CONTROLS)
    dates = study.dates["fit"]
    assigned = np.zeros((len(methods), len(dates)), dtype=int)
    for i, day in enumerate(dates[:4]):
        with np.load(study.out / "plans" / "fit" / f"{day}.npz") as plan:
            assigned[:, i] = [plan["code"].item(), *plan["controls"]]
    rows = []
    for world in WORLDS:
        env = study.envs[world]
        episodes = park.choices.old.all_episodes(dates, 5)
        neutral = evaluate(study, env, episodes, "neutral", None)
        with np.load(root / "e281_flow_memory" / f"s{seed}" / "fit" / world / "baseline.npz") as archived:
            for key in ("air", "max_do", "nh4", "day", "member"):
                np.testing.assert_array_equal(archived[key], neutral[key])
        for method, codes in zip(methods, assigned):
            schedule = DailySchedule("committed_scenario", None, np.repeat(codes, 5))
            trace = evaluate(study, env, episodes, method, None, select_profile=schedule)
            np.testing.assert_array_equal(exercise_code(trace["profile"]), np.repeat(codes, 5))
            selected = np.isin(trace["day"], dates[:4])
            if compare_full:
                source = PROJECT if method == METHOD else PARENT
                with np.load(root / source / f"s{seed}" / "fit" / world / f"{method}.npz") as full:
                    for key in ("air", "max_do", "nh4", "day", "member", "profile"):
                        np.testing.assert_array_equal(full[key][selected], trace[key][selected])
            for day, code in zip(dates[:4], codes):
                keep = trace["day"] == day
                np.testing.assert_array_equal(trace["member"][keep], np.arange(5))
                base = measures(neutral, keep)
                delta = measures(trace, keep) - base
                rows.append(dict(seed=seed, world=world, day=day, method=method, code=code,
                                 base_volume=base[0], saved_m3=-delta[0], nh_minutes=delta[1],
                                 do_minutes=delta[2], mean_nh4=delta[3]))
    table = pd.DataFrame(rows)
    path = study.out / "first_four_fit.csv"
    if compare_full:
        pd.testing.assert_frame_equal(pd.read_csv(path), table)
    else:
        save_complete(table, path)
    print(seed, len(rows), "daily physical comparisons. Full trace comparison:", compare_full, flush=True)


def summarize(root):
    frames = [pd.read_csv(root / PROJECT / f"s{seed}" / "first_four_fit.csv") for seed in range(10, 15)]
    days = pd.concat(frames, ignore_index=True)
    key = ["seed", "day", "world", "method"]
    assert len(days) == 160 and not days.duplicated(key).any()
    measures = ["base_volume", "saved_m3", "nh_minutes", "do_minutes", "mean_nh4"]
    per_seed = days.groupby(["seed", "world", "method"])[measures].mean()
    per_seed["saving_pct"] = 100 * per_seed.saved_m3 / per_seed.base_volume
    average = per_seed.groupby(["world", "method"]).mean().reset_index()
    save_complete(average, root / PROJECT / "first_four_fit_means.csv")
    return average


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, nargs="?", choices=range(10, 15))
    parser.add_argument("--compare-full", action="store_true")
    args = parser.parse_args()
    if args.seed is None:
        print(summarize(args.root).to_string(index=False))
    else:
        check(args.root, args.seed, args.compare_full)
