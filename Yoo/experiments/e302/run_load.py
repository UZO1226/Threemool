"""Fit on eligible complete days, then read today's load only as each intervention slot arrives."""
import argparse
import fcntl
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from load_rule import METHODS, FirstCrossing, signal, train

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e300"))
from run_prefix import (STAGES, WORLDS, HistoricalStudy, archived_inflow, baseline, check_path, eligible_days,
                        evaluate, historical_gate, options, park, publish, read_tables, save_complete,
                        stage_results, summarize)

PROJECT = "e302_load_crossing"


def slot_inputs(record):
    return np.stack([archived_inflow(record, 12 * slot)[[0, 2]] for slot in range(7)])


def rules_for_dates(history, windows, dates, stage):
    masks = eligible_days(dates, history["day"], stage)
    rules = {method: [None] * len(dates) for method in METHODS}
    unique, inverse = np.unique(masks, axis=0, return_inverse=True)
    for j, keep in enumerate(unique):
        for method in METHODS:
            rule = train(windows[keep], history["cost"][:, keep], history["volume"][:, keep], method)
            for i in np.flatnonzero(inverse == j):
                rules[method][i] = rule
    return rules


def verify_stream(rules, method, inputs):
    codes = []
    for rule, day in zip(rules, inputs, strict=True):
        if rule.fixed >= 0:
            codes.append(rule.fixed)
        else:
            values = signal(day, method)
            hits = values >= rule.threshold if rule.high else values <= rule.threshold
            possible = np.flatnonzero(hits & (np.arange(7) >= rule.start))
            codes.append(3 * int(possible[0]) + rule.profile if len(possible) else 0)
    return np.repeat(codes, 5)


def operate(root, stage, seed):
    if stage in ("early", "late") and not historical_gate(root, PROJECT, METHODS[0]):
        raise ValueError("historical gate failed")
    study = HistoricalStudy(seed, root / PROJECT)
    with (study.out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with np.load(root / "e292_calendar_coverage" / f"s{seed}" / "model_all_84.npz") as archive:
            history = {k: archive[k] for k in ("day", "cost", "volume")}
        assert len(history["day"]) == 84
        assert (np.diff(history["day"].astype("datetime64[D]")) == np.timedelta64(1, "D")).all()
        windows = np.stack([slot_inputs(study.days[d]) for d in history["day"]])
        dates = np.asarray(study.dates[stage])
        rules = rules_for_dates(history, windows, dates, stage)
        locked = {"day": dates, "training_days": history["day"]}
        for method, group in rules.items():
            locked[method] = np.array([[r.fixed, r.start, r.high, r.profile, *r.threshold] for r in group])
        dest = study.out / f"rules_{stage}.npz"
        if not dest.exists():
            publish(dest, **locked)
        with np.load(dest) as saved:
            assert set(saved.files) == set(locked)
            for key in locked:
                np.testing.assert_array_equal(saved[key], locked[key])
        episodes = park.choices.old.all_episodes(dates, 5)
        for world in WORLDS:
            cell = study.out / stage / world
            cell.mkdir(parents=True, exist_ok=True)
            for method in METHODS:
                path = cell / (method + ".npz")
                if not path.exists():
                    selector = FirstCrossing(rules[method], method)
                    trace = evaluate(study, study.envs[world], episodes, method, None, select_profile=selector)
                    publish(path, **trace, readings=np.stack(selector.received, axis=1),
                            code=np.repeat(selector.codes, 5))
        observed = np.stack([slot_inputs(study.days[d]) for d in dates])
        rows = []
        for world, table in zip(WORLDS, read_tables(root, seed, stage, False), strict=True):
            base = baseline(root, seed, stage, world)
            choices = options(table["delta"])
            for method in METHODS:
                expected = verify_stream(rules[method], method, observed)
                with np.load(study.out / stage / world / (method + ".npz")) as trace:
                    np.testing.assert_array_equal(trace["readings"], observed)
                    np.testing.assert_array_equal(trace["code"], expected)
                    np.testing.assert_array_equal(check_path(trace, table, base, choices), expected)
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
    p.add_argument("--seed", choices=range(10, 15), type=int)
    args = p.parse_args()
    if args.action == "operate":
        if args.stage is None or args.seed is None:
            p.error("operate requires stage and seed")
        print(operate(args.root, args.stage, args.seed).to_string(index=False), flush=True)
    else:
        stages = ("fit", "check") if args.action == "historical" else STAGES
        metrics, verdict = summarize(args.root, stages, project=PROJECT, methods=METHODS)
        prefix = "historical_" if args.action == "historical" else ""
        for name, table in (("metrics", metrics), ("verdict", verdict)):
            save_complete(table, args.root / PROJECT / (prefix + name + ".csv"))
        print(verdict.to_string(index=False), flush=True)
