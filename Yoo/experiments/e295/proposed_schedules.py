"""Measure hindsight opportunity among the schedules the three controllers actually proposed."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_audit import PROJECT, SOURCES, STAGES, WORLDS
from prescribe import LIMIT, baseline, by_date, check_path, objective, options
from profile_results import save_complete
from run_common import read_tables


def best_proposal(scores, offered):
    # Scores use original schedule IDs. Neutral wins if every offered gain is zero.
    mask = np.zeros_like(scores, dtype=bool)
    mask[:, 0] = True
    np.put_along_axis(mask, offered, True, axis=1)
    return np.where(mask, scores, -np.inf).argmax(axis=1)


def probe():
    scores = np.array([[0, 2, 2, 8], [0, -np.inf, -np.inf, 1], [0, 1, 2, 3]])
    offered = np.array([[2, 1, 2], [2, 1, 0], [0, 0, 0]])
    np.testing.assert_array_equal(best_proposal(scores, offered), [1, 0, 0])


def evaluate(root, seed, stage):
    tables = read_tables(root, seed, stage, False)
    actual = by_date(tables)
    days, cost, volume = (actual[k] for k in ("day", "cost", "volume"))
    np.testing.assert_array_equal(cost[:, :, 0], 0)
    assert np.isfinite(cost).all() and np.isfinite(volume).all() and (volume > 0).all()
    offers = {}
    for world, table in zip(WORLDS, tables):
        base = baseline(root, seed, stage, world)
        candidates = options(table["delta"])
        for method, project in SOURCES.items():
            path = root/project/f"s{seed}"/stage/world/f"{method}.npz"
            with np.load(path) as trace:
                codes = check_path(trace, table, base, candidates)
                np.testing.assert_array_equal(trace["day"], np.repeat(days, 5))
                np.testing.assert_array_equal(trace["code"], codes)
                np.testing.assert_array_equal(codes, np.repeat(codes[::5], 5))
            if method in offers:
                np.testing.assert_array_equal(offers[method], codes[::5])
            else:
                offers[method] = codes[::5]
    worst = (100 * cost[..., 0] / volume[:, :, None]).min(axis=0)
    safe = (cost[..., 1:] <= LIMIT).all(axis=(0, 3))
    scores = np.where(safe & (worst > 0), worst, -np.inf)
    scores[:, 0] = 0.
    selected = {name: best_proposal(scores, code[:, None]) for name, code in offers.items()}
    selected["three_proposals"] = best_proposal(scores, np.column_stack(list(offers.values())))
    full = scores.argmax(axis=1)
    np.testing.assert_array_equal(full, objective(cost, volume))
    selected["all_schedules"] = full
    joint = selected["three_proposals"]
    np.testing.assert_array_equal(joint > 0, np.logical_or.reduce([selected[k] > 0 for k in offers]))
    idx = np.arange(len(days))
    for method in offers:
        assert (scores[idx, selected[method]] <= scores[idx, joint]).all()
    assert (scores[idx, joint] <= scores[idx, full]).all()
    development = stage in ("early", "late")
    keep = slice(-20, None) if development else slice(None)
    assert len(days) == (40 if development else 12)
    detail = pd.DataFrame(dict(seed=seed, stage=stage, day=days))
    for k, code in offers.items():
        detail["offered_"+k] = code
    rows = []
    for name, code in selected.items():
        detail[name] = code
        effect = cost[:, idx, code][:, keep]
        assert (effect[..., 1:] <= LIMIT).all()
        for j, world in enumerate(WORLDS):
            saved, nh, oxygen, level = effect[j].mean(axis=0)
            percent = 100 * saved / volume[j, keep].mean()
            air_ok = percent >= .5 if development else percent > 0
            rows.append(dict(seed=seed, stage=stage, world=world, pool=name,
                             dates=len(days[keep]), useful_days=int((code[keep] > 0).sum()),
                             mean_daily_min_pct=scores[idx, code][keep].mean(),
                             saving_pct=percent, nh_minutes=nh, do_minutes=oxygen, mean_nh4=level,
                             strong=bool(air_ok and nh<=0 and oxygen<=0 and level<=.05)))
    metrics = pd.DataFrame(rows)
    columns = ["mean_daily_min_pct","saving_pct","nh_minutes","do_minutes","mean_nh4"]
    oracle = pd.read_csv(root/PROJECT/f"s{seed}"/f"opportunity_{stage}.csv").query("options=='full'").set_index("world")
    measured = metrics.query("pool=='all_schedules'").set_index("world")
    np.testing.assert_allclose(measured[columns], oracle.loc[measured.index, columns], rtol=0, atol=1e-9)
    np.testing.assert_array_equal(measured.useful_days, oracle.loc[measured.index, "active"])
    return metrics, detail.iloc[keep]


def report(root, stage, seeds, calendar_output=None):
    folder = root/PROJECT
    seeds = sorted(seeds)
    metrics = pd.concat([pd.read_csv(folder/f"s{s}"/f"proposal_metrics_{stage}.csv") for s in seeds])
    days = pd.concat([pd.read_csv(folder/f"s{s}"/f"proposal_days_{stage}.csv") for s in seeds])
    keys = ["seed", "day"]
    days = days.set_index(keys, verify_integrity=True).sort_index()
    by_method = list(SOURCES) + ["three_proposals", "all_schedules"]
    expected = pd.MultiIndex.from_product([seeds, sorted(by_method), sorted(WORLDS)], names=["seed","pool","world"])
    pd.testing.assert_index_equal(metrics.set_index(expected.names,verify_integrity=True).sort_index().index, expected)
    assert (metrics.stage == stage).all() and (days.stage == stage).all()
    audit_path = folder/f"candidate_filter_{stage}.csv"
    if audit_path.exists():
        audit = pd.read_csv(audit_path)
        audit = audit[audit.seed.isin(seeds)].set_index(keys+["method"],verify_integrity=True)
        for name in SOURCES:
            checked = audit.xs(name,level="method").sort_index()
            pd.testing.assert_index_equal(days.index,checked.index)
            np.testing.assert_array_equal(days[name] > 0, checked.chosen_useful)
            if name == "current_start":
                np.testing.assert_array_equal(days.all_schedules > 0, checked.possible)
    rows = []
    for pool in by_method:
        measured = metrics[metrics.pool==pool].set_index(["seed","world"])
        count = (days[pool]>0).groupby(level="seed").sum()
        for world in WORLDS:
            np.testing.assert_array_equal(count,measured.xs(world,level="world").loc[seeds].useful_days)
        passed = measured.strong.groupby(level="seed").all()
        rows.append(dict(stage=stage,pool=pool,seed_count=len(seeds),seed_days=len(days),useful_days=int(count.sum()),
                         mean_daily_min_pct=measured.mean_daily_min_pct.mean(),
                         joint_pass=int(passed.sum()),joint_seeds=" ".join(map(str,passed[passed].index))))
    summary = pd.DataFrame(rows)
    if calendar_output is not None:
        dates = sorted(days.index.get_level_values("day").unique())
        assert len(dates) == (20 if stage in ("early","late") else 12)
        grid = pd.MultiIndex.from_product([seeds,dates],names=keys)
        pd.testing.assert_index_equal(days.index,grid)
        coverage = (days[by_method]>0).groupby(level="day").sum()
        np.testing.assert_array_equal(coverage.sum(),summary.set_index("pool").loc[by_method,"useful_days"])
        assert (coverage.three_proposals <= coverage.all_schedules).all()
        save_complete(coverage.assign(stage=stage,seed_count=len(seeds)).reset_index(),calendar_output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("seeds", type=int, nargs="+", choices=range(10,15))
    parser.add_argument("--report", action="store_true", help="summarize previously verified seed files")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("duplicate seeds")
    probe()
    if args.report:
        calendar = args.root/PROJECT/f"proposal_calendar_{args.stage}.csv" if len(args.seeds)==5 else None
        table = report(args.root, args.stage, args.seeds, calendar_output=calendar)
        if len(args.seeds) == 5:
            save_complete(table, args.root/PROJECT/f"proposal_summary_{args.stage}.csv")
        print(table.to_string(index=False))
        raise SystemExit(0)
    for seed in args.seeds:
        metrics, days = evaluate(args.root, seed, args.stage)
        out = args.root/PROJECT/f"s{seed}"
        save_complete(metrics, out/f"proposal_metrics_{args.stage}.csv")
        save_complete(days, out/f"proposal_days_{args.stage}.csv")
        print(args.stage, seed, "verified three proposals against both plants", flush=True)
