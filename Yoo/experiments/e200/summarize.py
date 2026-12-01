"""Aggregate branch outcomes by date before selecting any direction."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(source, dest):
    frames = []
    for prefix in (108, 148):
        for seed in range(10, 15):
            for model in ("raw", "interpolated"):
                f = pd.read_csv(source / f"{prefix}_{seed}_{model}.csv")
                assert len(f) == 600
                assert set(f.arm) == {"down", "up", "base"}
                assert (f.prefix == prefix).all() and (f.seed == seed).all() and (f.model == model).all()
                frames.append(f)
    data = pd.concat(frames, ignore_index=True)
    keys = ["prefix", "seed", "day", "t", "model"]
    member = keys + ["member"]
    assert not data.duplicated(member + ["arm"]).any()
    assert data.groupby(keys + ["arm"]).size().eq(5).all()
    base = data.loc[data.arm == "base"].set_index(member)
    alt = data.loc[data.arm != "base"].join(base[["executed", "air", "nh_minutes", "do_minutes"]],
                                            on=member, rsuffix="_base").copy()
    alt["changed"] = alt.executed != alt.executed_base
    for metric in ("air", "nh_minutes", "do_minutes"):
        alt["delta_" + metric] = alt[metric] - alt[metric + "_base"]
    assert (alt.loc[~alt.changed, ["delta_air", "delta_nh_minutes", "delta_do_minutes"]] == 0).all().all()
    distinct = data.groupby(member).executed.nunique().rename("classes").reset_index()
    classes = distinct.groupby(["prefix", "seed", "model", "classes"]).size().rename("events").reset_index()
    means = alt.groupby(keys + ["arm"])[["delta_air", "delta_nh_minutes", "delta_do_minutes", "air_base", "changed"]].mean().reset_index()
    water = (means.delta_nh_minutes <= 0) & (means.delta_do_minutes <= 0)
    means["gain"] = water & (means.delta_air <= -1)
    means["material"] = water & (-means.delta_air >= .005 * means.air_base)
    date_keys = ["prefix", "seed", "day", "t"]
    assert means.groupby(date_keys + ["arm"]).model.nunique().eq(2).all()
    common = means.groupby(date_keys + ["arm"])[["gain", "material"]].all().unstack("arm")
    rows = []
    for (prefix, seed), g in common.groupby(level=["prefix", "seed"]):
        assert len(g) == 40
        row = dict(prefix=prefix, seed=seed)
        for criterion in ("gain", "material"):
            cand = g[criterion]
            counts = cand.sum()
            row.update({criterion + "_down": int(counts.down), criterion + "_up": int(counts.up),
                        criterion + "_either": int(cand.any(axis=1).sum())})
        row["extra_material_days"] = row["material_either"] - max(row["material_down"], row["material_up"])
        row["passes"] = row["gain_either"] >= 4 and row["extra_material_days"] >= 2
        rows.append(row)
    summary = pd.DataFrame(rows)
    dest.mkdir(exist_ok=True, parents=True)
    for df, name in ((means,"dates"), (classes,"classes"), (summary,"decisions")):
        df.to_csv(dest / (name + ".csv"), index=False)
    print(summary.to_string(index=False))
    print("Seeds passing both periods:", summary.groupby("seed").passes.all().sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    summarize(args.source, args.dest)
