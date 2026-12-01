"""Estimate native paired changes and compare mixtures at the limited shield's air."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("trend_comparison", HERE.parent / "e212/evaluate.py")
trend = module_from_spec(spec)
spec.loader.exec_module(trend)
SCALES = (800, 900, 1000, 1100, 1250)
WATER_TOL = 1e-7
AIR_TOL = 1e-6


def direct(limited, original):
    delta = limited - original
    air, nh, do = delta
    water_near = max(nh, do) <= 3 + WATER_TOL
    original_leads = (air >= -AIR_TOL and max(nh, do) > 3 + WATER_TOL
                      and min(nh, do) >= -3 - WATER_TOL)
    return dict(air=limited[0], nh=limited[1], do=limited[2], orig_air=original[0],
                orig_nh=original[1], orig_do=original[2], delta_air=air, delta_nh=nh,
                delta_do=do, water_near=water_near, kept=air <= AIR_TOL and water_near,
                original_leads=original_leads)


def run(root):
    dates = pd.read_csv(HERE.parent / "e211/dates.csv")
    prev = pd.read_csv(root / "e212/daily.csv")
    rows, matches, frames = [], [], []
    trend_names = [name.replace("rule", "trend") for name in trend.levels.RULES]
    shield_names = [f"shield_{s}" for s in SCALES]
    for prefix, subset in dates.groupby("prefix"):
        days = subset.day.tolist()
        for world, seed in product(("raw", "refit"), range(10, 15)):
            cell = Path(world) / f"p{prefix}_s{seed}"
            meta = dict(prefix=prefix, model=world, seed=seed)
            cell_prev = prev[(prev.prefix == prefix) & (prev.model == world) & (prev.seed == seed)]
            data = {name: cell_prev[cell_prev.policy == name].set_index("day")[trend.METRICS]
                    for name in trend_names}
            data["limited"] = trend.levels.day_scores(root / "e213" / cell / "limited.npz", days)
            for name, scale in zip(shield_names, SCALES):
                path = root / "e201" / cell / f"shield_actor_{scale}.npz"
                data[name] = trend.levels.day_scores(path, days)
            for name in ["limited", *shield_names]:
                frames.append(data[name].reset_index().assign(policy=name, **meta))
            for label, keep in [("all", days), ("replay", subset.loc[subset.replay_free, "day"])]:
                means = {key: values.loc[keep].mean().to_numpy() for key, values in data.items()}
                ids = dict(**meta, subset=label, days=len(keep))
                target = means["limited"]
                rows.append(dict(**ids, **direct(target, means["shield_1000"])))
                for family, names in [("trend", trend_names), ("original", shield_names)]:
                    points = np.stack([means[name] for name in names])
                    fit = trend.compare(points, target)
                    fit["limited_leads"] = fit.pop("guard_leads")
                    matches.append(dict(**ids, family=family, min_air=points[:, 0].min(),
                                        max_air=points[:, 0].max(), **fit))
    native, fits = pd.DataFrame(rows), pd.DataFrame(matches)
    keys = ["prefix", "subset", "days"]
    counts = native.groupby([*keys, "seed"])[["water_near", "kept", "original_leads"]].all().groupby(keys).sum()
    for name, group in fits.groupby("family"):
        pair = group.groupby([*keys, "seed"])[["eligible", "near", "strict", "limited_leads"]].all()
        counts = counts.join(pair.groupby(keys).sum().add_prefix(name + "_"))
    dest = root / "e213"
    for label, frame in [("daily", pd.concat(frames)), ("paired", native), ("comparisons", fits),
                         ("decisions", counts.reset_index())]:
        frame.to_csv(dest / f"{label}.csv", index=False)
    print(counts.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
