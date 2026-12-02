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


def load_history(root, seed):
    with np.load(root / "e292_calendar_coverage" / f"s{seed}" / "model_all_84.npz") as archive:
        return {k: archive[k] for k in ("day", "obs", "cost", "volume")}


SIGNALS = {method: method for method in METHODS}


def encode_rule(rule):
    return [rule.fixed, rule.start, rule.high, rule.profile, *rule.threshold]


def operate(root, stage, seed, *, project=PROJECT, signals=SIGNALS, history_loader=load_history,
            planner=rules_for_dates, encode=encode_rule, controller=FirstCrossing, replay=verify_stream,
            read_inputs=slot_inputs, controller_records=None):
    if stage in ("early", "late") and not historical_gate(root, project, next(iter(signals))):
        raise ValueError("historical gate failed")
    study = HistoricalStudy(seed, root / project)
    with (study.out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        history = history_loader(root, seed)
        assert len(history["day"]) == 84
        assert (np.diff(history["day"].astype("datetime64[D]")) == np.timedelta64(1, "D")).all()
        windows = np.stack([read_inputs(study.days[d]) for d in history["day"]])
        dates = np.asarray(study.dates[stage])
        rules = planner(history, windows, dates, stage)
        assert set(rules) == set(signals)
        locked = {"day": dates, "training_days": history["day"]}
        for method, group in rules.items():
            locked[method] = np.array([encode(r) for r in group])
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
            for method in signals:
                path = cell / (method + ".npz")
                if not path.exists():
                    selector = controller(rules[method], signals[method])
                    observe = getattr(selector, "observe_step", None)
                    env = study.envs[world]
                    trace = evaluate(study, env, episodes, method, None, select_profile=selector,
                                     observe_prefix=observe, prefix_length=env.T if observe is not None else 0)
                    publish(path, **trace, readings=np.stack(selector.received, axis=1),
                            code=np.repeat(selector.codes, 5),
                            **(controller_records(selector) if controller_records else {}))
        observed = np.stack([read_inputs(study.days[d]) for d in dates])
        rows = []
        for world, table in zip(WORLDS, read_tables(root, seed, stage, False), strict=True):
            base = baseline(root, seed, stage, world)
            choices = options(table["delta"])
            for method in signals:
                expected = replay(rules[method], signals[method], observed)
                with np.load(study.out / stage / world / (method + ".npz")) as trace:
                    np.testing.assert_array_equal(trace["readings"], observed)
                    np.testing.assert_array_equal(trace["code"], expected)
                    np.testing.assert_array_equal(check_path(trace, table, base, choices), expected)
            metrics, _ = stage_results(root, seed, stage, world, dict.fromkeys(signals, project))
            rows.extend(metrics)
        frame = pd.DataFrame(rows)
        save_complete(frame, study.out / f"metrics_{stage}.csv")
        return frame


def main(project=PROJECT, signals=SIGNALS, history_loader=load_history, planner=rules_for_dates, validate=None,
         **policy_options):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("operate", "historical", "all"))
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--seed", choices=range(10, 15), type=int)
    args = p.parse_args()
    if args.action == "operate":
        if args.stage is None or args.seed is None:
            p.error("operate requires stage and seed")
        table = operate(args.root, args.stage, args.seed, project=project, signals=signals,
                        history_loader=history_loader, planner=planner, **policy_options)
        if validate is not None:
            validate(args.root, args.stage, args.seed)
        print(table.to_string(index=False), flush=True)
    else:
        stages = ("fit", "check") if args.action == "historical" else STAGES
        metrics, verdict = summarize(args.root, stages, project=project, methods=tuple(signals))
        prefix = "historical_" if args.action == "historical" else ""
        for name, table in (("metrics", metrics), ("verdict", verdict)):
            save_complete(table, args.root / project / (prefix + name + ".csv"))
        print(verdict.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
