"""Measure a shared-rule hindsight bound and physically replay its chosen calendars."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from common_response import measured, optimize, probe, trigger_features
from run_load import HistoricalStudy, WORLDS, baseline, check_path, options, read_tables, save_complete
from prescribe import by_date, physical_run

PROJECT = "e308_shared_response_bound"


def load(root, seed, stage):
    tables = read_tables(root, seed, stage, False)
    d = by_date(tables)
    for i, world in enumerate(WORLDS):
        path = root / "e302_load_crossing" / f"s{seed}" / stage / world / "load.npz"
        with np.load(path) as old:
            request = old["code"][::5]
            np.testing.assert_array_equal(old["code"], np.repeat(request, 5))
            np.testing.assert_array_equal(old["day"], np.repeat(d["day"], 5))
            x = trigger_features(request, old["readings"])
            if i:
                np.testing.assert_array_equal(d["request"], request)
                np.testing.assert_array_equal(d["features"], x)
            d.update(request=request, features=x)
    return tables, d


def run(root, seed):
    stages = ("fit", "check")
    study = HistoricalStudy(seed, root / PROJECT)
    inputs = [load(root, seed, stage) for stage in stages]
    data = [d for tables, d in inputs]
    reference = pd.read_csv(root / "e305_profile_opportunity" / "historical_bounds.csv")
    ref = reference[(reference.seed == seed) & (reference.pool == "may_cancel")].set_index("stage")
    separate = [optimize([d], range(8)) for d in data]
    results = {}
    for name, actions, split in (("constant", range(8), False), ("cancel_only", range(2), True),
                                 ("full", range(8), True)):
        rule, score = optimize(data, actions, split)
        results[name] = ([rule, rule], score)
    results["separate"] = ([r for r, s in separate], min(s for r, s in separate))
    assert max(results["constant"][1], results["cancel_only"][1]) <= results["full"][1] + 1e-9
    assert results["full"][1] <= results["separate"][1] + 1e-9
    rows, calendar = [], []
    for name, (rules, common) in results.items():
        achieved = []
        for stage, (tables, d), rule, (_, solo) in zip(stages, inputs, rules, separate, strict=True):
            np.testing.assert_array_equal(d["day"], study.dates[stage])
            ids = rule.apply(d)
            pct = measured(d, ids[None, :])[:, 0]
            assert np.isfinite(pct).all() and solo <= ref.loc[stage, "best_common_pct"] + 1e-7
            achieved.append(min(pct))
            rows.append(dict(seed=seed, stage=stage, method=name, common_pct=common,
                             stage_pct=min(pct), raw_pct=pct[0], refit_pct=pct[1], **vars(rule)))
            if name == "full":
                for wi, world in enumerate(WORLDS):
                    path = physical_run(study, stage, world, name, None, np.repeat(ids, 5))
                    base = baseline(root, seed, stage, world)
                    with np.load(path) as trace:
                        code = check_path(trace, tables[wi], base, options(tables[wi]["delta"]))
                        np.testing.assert_array_equal(code, np.repeat(ids, 5))
                        np.testing.assert_allclose(100*(1-trace["air"].sum()/base["air"].sum()),
                                                   pct[wi], atol=1e-9, rtol=0)
                for day, request, chosen in zip(d["day"], d["request"], ids, strict=True):
                    calendar.append(dict(seed=seed, stage=stage, day=day, request=request, chosen=chosen))
        np.testing.assert_allclose(min(achieved), common, rtol=0, atol=1e-9)
    save_complete(pd.DataFrame(rows), study.out / "bounds.csv")
    save_complete(pd.DataFrame(calendar), study.out / "witness.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    args = parser.parse_args()
    probe()
    if args.seed is not None:
        run(args.root, args.seed)
    else:
        out = args.root / PROJECT
        for kind, count in (("bounds", 40), ("witness", 120)):
            df = pd.concat([pd.read_csv(out / f"s{s}" / (kind + ".csv")) for s in range(10, 15)])
            assert len(df) == count
            save_complete(df, out / (kind + ".csv"))
        df = pd.read_csv(out / "bounds.csv").query('stage == "fit"').copy()
        df["passed"] = df.common_pct > 0
        counts = df.groupby("method").passed.sum()
        save_complete(counts.reset_index(), out / "verdict.csv")
        print(counts.to_string())
