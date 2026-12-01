"""Audit within-plant policy contrasts, then compare the two sensor assignments."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e282.response import MAPPINGS, STAGES, outcomes, scales
from head import save_complete


def daily(folder, stage, size, seed, world, mapping, direction):
    data = []
    for alpha in (0., size):
        with np.load(folder / f"{alpha:g}.npz") as f:
            assert f["scale"] == alpha and (f["seed"], f["world"], f["mapping"]) == (seed, world, mapping)
            np.testing.assert_array_equal(f["coordinates"], alpha*direction)
            nh4, costs = f["nh4"], f["outcomes"]
            if "air" in f:
                np.testing.assert_array_equal(outcomes(f["air"], nh4, f["max_do"]), costs)
            np.testing.assert_array_equal(15*(nh4 > 4).sum(axis=1), costs[:, 1])
            n = 200 if stage in ("early", "late") else 60
            assert nh4.shape == (n, 95) and costs.shape == (n, 3)
            idx = pd.MultiIndex.from_arrays([f["day"], f["member"]], names=["day","member"])
            assert idx.is_unique and len(idx.levels[0]) == n//5 and set(idx.levels[1]) == set(range(5))
            values = pd.DataFrame(costs, columns=["air", "nh", "do"], index=idx)
            values["mean_nh4"] = nh4.mean(axis=1)
            assert np.isfinite(values).all().all()
            data.append(values)
    assert data[0].index.equals(data[1].index)
    before = data[0].groupby("day").mean()
    paired = (data[1]-data[0]).groupby("day").mean().assign(base_air=before.air)
    if stage in ("early", "late"):
        paired = paired.iloc[20:]
        endpoints = ("2021-09-11","2021-09-30") if stage == "early" else ("2021-10-21","2021-11-09")
        assert (paired.index[0], paired.index[-1]) == endpoints
    return paired.reset_index().assign(seed=seed, stage=stage, world=world, mapping=mapping, scale=size)


def classify(table):
    gain = -100*table.air / table.base_air
    is_dev = table.stage.isin(["early", "late"])
    ok_air = (is_dev & (gain >= .5)) | (~is_dev & (gain > 0))
    basic = ok_air & (table.nh <= 0) & (table["do"] <= 0)
    return table.assign(saving_pct=gain, basic=basic, strong=basic & (table.mean_nh4 <= .05))


def verify_original(metrics, results):
    old = results / "e280_interior"
    extras = pd.read_csv(old / "extra.csv").query("method == 'quadratic'").set_index(["seed", "world"])
    checks = pd.read_csv(old / "backtracking.csv").query("method == 'quadratic'").set_index(["seed", "world", "scale"])
    cols = ["air", "nh", "do", "mean_nh4"]
    for row in metrics.query("mapping == 'legacy'").itertuples(index=False):
        if row.stage == "fit":
            previous = extras.loc[(row.seed, row.world)][["actual_"+k for k in cols]]
        elif row.stage == "check" and row.seed == 10:
            previous = checks.loc[(row.seed, row.world, row.scale), ["air", "nh", "do", "mean_nh4_change"]]
        else:
            continue
        np.testing.assert_allclose([getattr(row, k) for k in cols], previous.to_numpy(dtype=float), rtol=0, atol=1e-8)


def report(results):
    out = results / "e282_sensor_mapping"
    days = []
    for seed in (10, 13):
        with np.load(results / f"e280_interior/s{seed}/quadratic/extra/proposal.npz") as a:
            coefficient = a["coefficient"]
        for stage in STAGES:
            for world in ("raw", "refit"):
                for mapping in MAPPINGS:
                    for size in scales(seed, stage)[1:]:
                        folder = out / f"s{seed}" / world / mapping / stage
                        days.append(daily(folder, stage, size, seed, world, mapping, coefficient))
    days = pd.concat(days, ignore_index=True)
    key = ["seed", "stage", "world", "mapping", "scale"]
    assert not days.duplicated(key+["day"]).any()
    cols = ["air", "nh", "do", "mean_nh4", "base_air"]
    metrics = classify(days.groupby(key)[cols].mean().reset_index())
    assert len(metrics) == 40
    verify_original(metrics, results)
    joint = metrics.groupby(["seed","mapping","stage","scale"]).agg(
        models=("world","size"), worst_saving_pct=("saving_pct","min"),
        basic=("basic","all"), strong=("strong","all")).reset_index()
    assert (joint.models == 2).all()
    development = metrics[metrics.stage.isin(["early","late"])].groupby(["seed","mapping"])
    dev = development.agg(conditions=("stage","size"), basic_cells=("basic","sum"),
                          strong_cells=("strong","sum"), all_strong=("strong","all")).reset_index()
    assert (dev.conditions == 4).all()
    fields = ["saving_pct","nh","do","mean_nh4","basic","strong"]
    key = ["seed","stage","world","scale"]
    original, corrected = (metrics[metrics.mapping == m].set_index(key)[fields] for m in MAPPINGS)
    comparison = original.join(corrected, lsuffix="_legacy", rsuffix="_corrected", validate="one_to_one")
    for name in fields[:4]:
        comparison[name+"_difference"] = comparison[name+"_corrected"]-comparison[name+"_legacy"]
    comparison["verdict_changed"] = comparison.strong_legacy != comparison.strong_corrected
    mae = []
    for world in ("raw", "refit"):
        path = out / world / "recorded_mae.csv"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == json.loads((path.parent / "model.json").read_text())["mae"]
        mae.append(pd.read_csv(path))
    mae = pd.concat(mae, ignore_index=True)
    assert len(mae) == 120 and (mae.n == 1900).all() and not mae.duplicated(["world","stage","mapping","member","sensor"]).any()
    for name, frame in (("daily", days), ("metrics", metrics), ("joint", joint), ("development", dev),
                        ("mapping_effect", comparison.reset_index()), ("recorded_mae", mae)):
        save_complete(frame, out / f"{name}.csv")
    print(dev.to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    args = p.parse_args()
    report(args.results)
