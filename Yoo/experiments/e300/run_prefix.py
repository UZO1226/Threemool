"""Run the delayed selector in the physical simulator, then score its locked schedule."""
import argparse
import fcntl
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from match_prefix import METHODS, ObservedSchedule, eligible_days, schedule
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "e295"))
from inflow_update import archived_inflow
sys.path.insert(0, str(EXP / "e298"))
from run_days import (STAGES, WORLDS, HistoricalStudy, baseline, check_path, historical_gate, opening_observation,
                      options, publish, read_tables, save_complete, stage_results)
from prescribe import evaluate, park
from results import summarize

PROJECT = "e300_influent_analogs"


def recorded_prefix(record):
    return np.stack([archived_inflow(record, step) for step in range(13)])


def operate(root, stage, seed):
    if stage in ("early", "late") and not historical_gate(root, PROJECT, METHODS[0]):
        raise ValueError("historical gate failed")
    study = HistoricalStudy(seed, root / PROJECT)
    with (study.out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with np.load(root / "e292_calendar_coverage" / f"s{seed}" / "model_all_84.npz") as model:
            history = {k: model[k] for k in ("day", "obs", "cost", "volume")}
        assert len(history["day"]) == 84
        assert (np.diff(history["day"].astype("datetime64[D]")) == np.timedelta64(1, "D")).all()
        history["prefix"] = np.stack([recorded_prefix(study.days[d]) for d in history["day"]])
        dates = np.asarray(study.dates[stage])
        eligible = eligible_days(dates, history["day"], stage)
        episodes = park.choices.old.all_episodes(dates, 5)
        for world in WORLDS:
            folder = study.out / stage / world
            folder.mkdir(parents=True, exist_ok=True)
            for method in METHODS:
                path = folder / (method + ".npz")
                if path.exists():
                    continue
                selector = ObservedSchedule(history, eligible, method)
                trace = evaluate(study, study.envs[world], episodes, method, None, select_profile=selector,
                                 observe_prefix=selector.observe, prefix_length=13)
                publish(path, **trace, initial=selector.initial, prefix=selector.prefix,
                        neighbors=selector.neighbors, code=selector.codes)
        # Reconstruct the measurements without using either plant's trajectory or next-state arrays.
        openings = np.stack([opening_observation(study.days[d]) for d in dates])
        prefixes = np.stack([recorded_prefix(study.days[d]) for d in dates])
        plans = {}
        for method in METHODS:
            replay = [schedule(history, mask, x, window, method)
                      for mask, x, window in zip(eligible, openings, prefixes, strict=True)]
            plans[method] = (np.repeat([c for c, _ in replay], 5), np.stack([n for _, n in replay]))
        rows = []
        for world, table in zip(WORLDS, read_tables(root, seed, stage, False), strict=True):
            base = baseline(root, seed, stage, world)
            choices = options(table["delta"])
            for method, (codes, neighbors) in plans.items():
                with np.load(study.out / stage / world / (method + ".npz")) as trace:
                    np.testing.assert_array_equal(trace["initial"], openings)
                    np.testing.assert_array_equal(trace["prefix"], prefixes)
                    np.testing.assert_array_equal(trace["neighbors"], neighbors)
                    np.testing.assert_array_equal(trace["code"], codes)
                    np.testing.assert_array_equal(trace["profile"][:, 0], 0)
                    for k in ("air", "nh4", "max_do"):
                        np.testing.assert_array_equal(trace[k][:, :12], base[k][:, :12])
                    np.testing.assert_array_equal(codes, check_path(trace, table, base, choices))
            metrics, _ = stage_results(root, seed, stage, world, dict.fromkeys(METHODS, PROJECT))
            rows.extend(metrics)
        frame = pd.DataFrame(rows)
        save_complete(frame, study.out / f"metrics_{stage}.csv")
        return frame


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("operate", "historical", "all"))
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    args = p.parse_args()
    if args.action == "operate":
        if args.stage is None or args.seed is None:
            p.error("operate requires --stage and --seed")
        print(operate(args.root, args.stage, args.seed).to_string(index=False), flush=True)
    else:
        stages = ("fit", "check") if args.action == "historical" else STAGES
        metrics, verdict = summarize(args.root, stages, project=PROJECT, methods=METHODS)
        prefix = "historical_" if args.action == "historical" else ""
        for name, frame in (("metrics", metrics), ("verdict", verdict)):
            save_complete(frame, args.root / PROJECT / (prefix + name + ".csv"))
        print(verdict.to_string(index=False), flush=True)
