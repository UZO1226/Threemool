"""Reconstruct paired aeration, water, and historical admission from physical traces."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from memory import ARMS, STAGES, TRACE, WORLDS, AIR_MAX, ROOT, verify_existing
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e264"))
from head import save_complete


def daily(trace, dates):
    values = np.column_stack([trace["air"].sum(axis=1) * .25,
                              (trace["nh4"] > 4).sum(axis=1) * 15,
                              (trace["max_do"] > 2).sum(axis=1) * 15,
                              trace["nh4"].mean(axis=1)])
    df = pd.DataFrame(values, columns=["air", "nh", "do", "mean_nh4"])
    df["day"], df["member"] = trace["day"], trace["member"]
    counts = df.groupby("day").member.agg(["size", "nunique"])
    assert (counts == 5).all().all() and set(df.member) == set(range(5))
    return df.groupby("day")[["air", "nh", "do", "mean_nh4"]].mean().loc[dates]


def passed(saving, nh, do, level, minimum):
    air_ok = saving > 0 if minimum == 0 else saving >= minimum
    basic = bool(air_ok and nh <= 0 and do <= 0)
    return basic, bool(basic and level <= .05)


def audit(folder, seed, stage, world):
    traces = {}
    for arm in ARMS:
        with np.load(folder / f"{arm}.npz") as f:
            trace = dict(f)
        dates = np.unique(trace["day"])
        dev = stage in ("early", "late")
        n = 40 if dev else 12
        assert dates.size == n and len(trace["member"]) == n * 5
        assert all(trace[k].shape == (n * 5, 95) and np.isfinite(trace[k]).all() for k in TRACE)
        prev = trace["nominal_air" if arm == "nominal" else "air"][:, :-1]
        np.testing.assert_array_equal(trace["actor_previous"][:, 1:], (prev / AIR_MAX).astype(np.float32))
        if arm == "baseline":
            np.testing.assert_array_equal(trace["nominal_air"], trace["air"])
            if not dev:
                group = "baseline" if stage == "fit" else "isotropic"
                source = ROOT / f"e278_whole_policy/s{seed}/{group}/{stage}/{world}"
                zero = "_".join([float(0).hex()] * 3) + ".npz"
                with np.load(source / zero) as original:
                    for key in ("day", "member", "nh4"):
                        np.testing.assert_array_equal(trace[key], original[key])
                    totals = np.column_stack([np.add.accumulate(.25 * trace["air"], axis=1)[:, -1],
                                              15 * (trace["nh4"] > 4).sum(axis=1),
                                              15 * (trace["max_do"] > 2).sum(axis=1)])
                    np.testing.assert_array_equal(totals, original["outcomes"])
        else:
            for key in ("day", "member"):
                np.testing.assert_array_equal(trace[key], traces["baseline"][key])
            np.testing.assert_array_equal(trace["actor_previous"][:, 0], traces["baseline"]["actor_previous"][:, 0])
        if dev and arm != "nominal":
            verify_existing(trace, seed, stage, world, 1000 if arm == "baseline" else 900)
        traces[arm] = trace
    for key in TRACE:
        np.testing.assert_array_equal(traces["executed"][key][:, 0], traces["nominal"][key][:, 0])
    selected_dates = dates[20:] if dev else dates
    if dev:
        endpoints = ("2021-09-11", "2021-09-30") if stage == "early" else ("2021-10-21", "2021-11-09")
        assert tuple(selected_dates[[0, -1]]) == endpoints
    base = daily(traces["baseline"], selected_dates)
    metrics, days = [], []
    mask = np.isin(traces["baseline"]["day"], selected_dates)
    for arm in ARMS[1:]:
        trace = traces[arm]
        diff = daily(trace, selected_dates) - base
        summary = diff.mean()
        saving = -100 * summary.air / base.air.mean()
        basic, strong = passed(saving, summary.nh, summary["do"], summary.mean_nh4, .5 if dev else 0)
        labels = dict(seed=seed, stage=stage, world=world, method=arm)
        days.append(diff.assign(**labels, base_air=base.air).reset_index())
        metrics.append(dict(**labels, **summary.to_dict(), saving_pct=saving, basic=basic, strong=strong,
                            different_air=int(np.count_nonzero(trace["air"][mask] != trace["nominal_air"][mask])),
                            total_steps=int(mask.sum() * 95)))
    return metrics, days


def verdict(metrics):
    rows = []
    for (seed, method), data in metrics.groupby(["seed", "method"]):
        historical = data.stage.isin(["fit", "check"])
        assert len(data) == 8 and not data.duplicated(["stage", "world"]).any()
        admitted = bool(data.loc[historical, "strong"].all())
        basic = bool(data.loc[~historical, "basic"].all())
        strong = bool(data.loc[~historical, "strong"].all())
        rows.append(dict(seed=seed, method=method, admitted=admitted, basic=basic, strong=strong,
                         admitted_basic=admitted and basic, admitted_strong=admitted and strong))
    return pd.DataFrame(rows)


def toy():
    assert passed(0., 0., 0., 0., 0.) == (False, False)
    assert passed(.5, 0., 0., .05, .5) == (True, True)
    assert passed(.5, .01, 0., -.1, .5) == (False, False)
    assert passed(.5, 0., 0., np.nextafter(.05, 1.), .5) == (True, False)
    x = np.zeros((5, 95))
    x[0, 0] = 4
    x[1, 0] = 4.1
    frame = daily(dict(air=np.ones_like(x), nh4=x, max_do=x / 2,
                       day=["D"]*5, member=np.arange(5)), ["D"])
    np.testing.assert_allclose(frame.iloc[0], [23.75, 3., 3., 8.1/475])
    mock = pd.DataFrame([dict(seed=10, method="nominal", stage=stage, world=w, basic=True, strong=True)
                         for stage in STAGES for w in WORLDS])
    mock.loc[0, "strong"] = False
    row = verdict(mock).iloc[0]
    assert row.strong and not row.admitted_strong


def report(out, seeds):
    metrics, days = [], []
    for seed in seeds:
        for stage in STAGES:
            for world in WORLDS:
                results, tables = audit(out / f"s{seed}" / stage / world, seed, stage, world)
                metrics.extend(results)
                days.extend(tables)
    frame = pd.DataFrame(metrics)
    target = out if len(seeds) > 1 else out / f"s{seeds[0]}"
    for name, table in (("metrics", frame), ("daily", pd.concat(days)), ("verdict", verdict(frame))):
        save_complete(table, target / f"{name}.csv")
    print(verdict(frame).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    parser.add_argument("--toy", action="store_true")
    parser.add_argument("--stage", choices=STAGES, help="Print one completed stage for the selected seed")
    args = parser.parse_args()
    toy()
    if args.stage:
        if args.seed is None:
            parser.error("--stage requires --seed")
        rows = []
        for world in WORLDS:
            measured, _ = audit(args.out / f"s{args.seed}" / args.stage / world, args.seed, args.stage, world)
            rows.extend(measured)
        print(pd.DataFrame(rows).to_csv(index=False), end="")
    elif not args.toy:
        report(args.out, [args.seed] if args.seed else range(10, 15))
