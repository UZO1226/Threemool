"""Rebuild development summaries from the 95 physical transitions on the specified 20 dates."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load(path, days):
    with np.load(path) as archive:
        day, member = archive["day"], archive["member"]
        selected = np.flatnonzero(np.isin(day, days))
        selected = selected[np.lexsort((member[selected], day[selected]))]
        np.testing.assert_array_equal(day[selected], np.repeat(days, 5))
        np.testing.assert_array_equal(member[selected], np.tile(np.arange(5), len(days)))
        traces = {k: archive[k][selected] for k in ("air", "nh4", "max_do")}
    for values in traces.values():
        assert values.shape == (100, 95) and np.isfinite(values).all()
    return traces


def compare(results):
    out = results / "e282_sensor_mapping"
    metrics = pd.read_csv(out / "metrics.csv")
    dev = metrics[metrics.stage.isin(["early", "late"])].copy()
    keys = ["seed", "world", "stage", "mapping"]
    assert len(dev) == 16 and not dev.duplicated(keys).any() and (dev.scale == 1.).all()
    counts = []
    for row in dev.itertuples(index=False):
        start = "2021-09-11" if row.stage == "early" else "2021-10-21"
        dates = pd.date_range(start, periods=20).strftime("%Y-%m-%d").to_numpy()
        part = out / f"s{row.seed}" / row.world / row.mapping / row.stage
        if row.mapping == "corrected":
            base_path = part / "0.npz"
        elif row.stage == "early":
            base_path = results / f"e201/{row.world}/p108_s{row.seed}/shield_actor_1000.npz"
        else:
            base_path = results / f"e260_cross/c108_p108/{row.world}/s{row.seed}_1000.npz"
        base = load(base_path, dates)
        candidate = load(part / "1.npz", dates)
        # Each episode has 95 transitions, each day has five model members. Both arms share all 100 pairs.
        supply = (candidate["air"] - base["air"]).sum() * .25 / 100
        baseline_supply = base["air"].sum() * .25 / 100
        saving = -100 * supply / baseline_supply
        mean_nh4 = (candidate["nh4"] - base["nh4"]).mean()
        crossings = {}
        for sensor, column, limit in (("nh4", "nh", 4.), ("max_do", "do", 2.)):
            before, after = base[sensor] > limit, candidate[sensor] > limit
            added = int((after & ~before).sum())
            cleared = int((before & ~after).sum())
            np.testing.assert_allclose((added - cleared) * 15 / 100, getattr(row, column))
            crossings[column + "_added"] = added
            crossings[column + "_cleared"] = cleared
        np.testing.assert_allclose([supply, baseline_supply, saving, mean_nh4],
                                   [row.air, row.base_air, row.saving_pct, row.mean_nh4], rtol=1e-10, atol=1e-9)
        basic = saving >= .5 and crossings["nh_added"] <= crossings["nh_cleared"] and crossings["do_added"] <= crossings["do_cleared"]
        assert row.basic == basic and row.strong == (basic and mean_nh4 <= .05)
        counts.append(crossings)
    table = pd.concat([dev.reset_index(drop=True), pd.DataFrame(counts)], axis=1)
    return table.sort_values(keys).reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("verified_csv", type=Path)
    args = parser.parse_args()
    frame = compare(args.results)
    frame.to_csv(args.verified_csv, index=False)
    print(frame.groupby(["seed", "mapping"]).strong.sum().to_string())
