"""Cross-check shared controls and assemble the registered counts for the tenth review."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def controller_table(results):
    counts = []
    fixed = None
    keys = ["seed", "stage", "world"]
    values = ["saving_pct", "air", "nh", "do", "mean_nh4", "basic", "strong"]
    for project, methods in (("e281_flow_memory", ("executed", "nominal")),
                             ("e283_water_feedback", ("executed", "cumulative", "last"))):
        source = results / project
        m = pd.read_csv(source/"metrics.csv")
        decision = pd.read_csv(source/"verdict.csv")
        assert set(m.method) == set(decision.method) == set(methods)
        for method in methods:
            data = m[m.method == method].set_index(keys).sort_index()
            expected = pd.MultiIndex.from_product([range(10,15), sorted(["fit","check","early","late"]),
                                                   ["raw","refit"]], names=keys)
            pd.testing.assert_index_equal(data.index, expected)
            if method == "executed":
                control = data[values]
                if fixed is not None:
                    pd.testing.assert_frame_equal(fixed, control, check_exact=True)
                fixed = control
            dev = data.loc[data.index.get_level_values("stage").isin(["early","late"])]
            past = data.loc[~data.index.get_level_values("stage").isin(["early","late"])]
            reported = decision[decision.method == method].set_index("seed").sort_index()
            admitted = past.strong.groupby(level="seed").all()
            for column in ("strong","basic"):
                raw = dev[column].groupby(level="seed").all()
                np.testing.assert_array_equal(raw.index, reported.index)
                np.testing.assert_array_equal(raw, reported[column])
                np.testing.assert_array_equal(admitted & raw, reported["admitted_"+column])
            np.testing.assert_array_equal(admitted, reported.admitted)
            counts.append(dict(experiment=project.split("_")[0], method=method, policy_seeds=len(reported),
                               historical_admitted=admitted.sum(), development_strong_cells=dev.strong.sum(),
                               development_cells=len(dev), all_development_basic=reported.basic.sum(),
                               all_development_strong=reported.strong.sum(),
                               admitted_all_basic=reported.admitted_basic.sum(),
                               admitted_all_strong=reported.admitted_strong.sum()))
    return pd.DataFrame(counts)


def verify_development_records(results):
    keys = ["seed", "stage", "world", "method"]
    memory = pd.read_csv(results / "e281_flow_memory/metrics.csv")
    feedback = pd.read_csv(results / "e283_water_feedback/metrics.csv")
    combined = pd.concat([memory[memory.method == "nominal"], feedback], ignore_index=True)
    complete = combined[combined.stage.isin(["early", "late"])].set_index(keys)
    assert len(complete) == 80 and complete.index.is_unique
    for source, size in (("september_controls.csv", 40), ("development_failures.csv", 20)):
        old = pd.read_csv(Path(__file__).with_name(source)).set_index(keys)
        assert len(old) == size and old.index.is_unique
        expected = complete.loc[old.index, old.columns]
        pd.testing.assert_frame_equal(expected, old, rtol=1e-11, atol=1e-11)
        if source == "development_failures.csv":
            assert not complete.loc[old.index, "strong"].any()
            assert len(old.reset_index()[["seed", "method"]].drop_duplicates()) == 20


def mapping_table(results):
    source = results/"e282_sensor_mapping"
    metrics = pd.read_csv(source/"metrics.csv")
    key = ["seed","stage","world","mapping","scale"]
    assert len(metrics) == 40 and not metrics.duplicated(key).any()
    focus = pd.read_csv(source/"focal_metrics.csv").set_index(key).sort_index()
    assert len(focus) == 8
    pd.testing.assert_frame_equal(metrics.set_index(key).loc[focus.index, focus.columns], focus,
                                  check_exact=False, rtol=1e-12, atol=1e-12)
    rows = []
    for (seed, mapping), group in metrics.groupby(["seed","mapping"]):
        past = group[group.stage == "fit"].set_index("world")
        assert set(past.index) == {"raw","refit"} and len(past) == 2 and (past.scale == 1).all()
        check = group[group.stage == "check"]
        scale_pass = check.groupby("scale").strong.all()
        assert set(scale_pass.index) == ({.25,.5,1.} if seed == 10 else {1.})
        assert (check.groupby("scale").world.nunique() == 2).all()
        dev = group[group.stage.isin(["early","late"])]
        assert len(dev) == 4 and (dev.scale == 1).all() and not dev.duplicated(["stage","world"]).any()
        rows.append(dict(seed=seed, mapping=mapping, fit_both=past.strong.all(),
                         scales_passing_check=",".join(f"{s:g}" for s in scale_pass.index[scale_pass]),
                         fit_and_any_check=past.strong.all() and scale_pass.any(),
                         development_strong_cells=dev.strong.sum(), development_cells=len(dev)))
    table = pd.DataFrame(rows).sort_values(["seed","mapping"])
    dev = pd.read_csv(source/"development.csv").sort_values(["seed","mapping"])
    np.testing.assert_array_equal(table[["seed","mapping"]], dev[["seed","mapping"]])
    np.testing.assert_array_equal(table.development_strong_cells, dev.strong_cells)
    return table


def report(results):
    # Finish all cross-checks before publishing either comparison.
    controllers = controller_table(results)
    mappings = mapping_table(results)
    verify_development_records(results)
    for name, frame in (("controller_comparison",controllers), ("mapping_comparison",mappings)):
        path = results/"e283_water_feedback"/f"{name}.csv"
        tmp = path.with_suffix(".tmp")
        frame.to_csv(tmp, index=False)
        tmp.replace(path)
        print(frame.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    report(p.parse_args().results)
