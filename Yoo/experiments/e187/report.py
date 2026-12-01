"""Report matched-air outcomes for all predeclared reactor model and shield pairs."""
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/jio/fcsrl_src/results")
OUT = ROOT / "e187/main"
SCALES = (800, 900, 1000, 1100, 1200)


def read_point(arm, seed, world, mode, scale):
    if scale == 1000:
        path = ROOT / "e174/main" / arm / f"seed_{seed}/{world}_{mode}.npz"
    else:
        path = OUT / arm / f"seed_{seed}/{world}_{mode}_{scale}.npz"
    with np.load(path) as z:
        dates = np.arange("2021-10-01","2021-11-10", dtype="datetime64[D]").astype(str)
        np.testing.assert_array_equal(z["day"], np.repeat(dates, 5))
        np.testing.assert_array_equal(z["member"], np.tile(np.arange(5), 40))
        for key in ("air", "nh4", "do"):
            assert z[key].shape == (200, 95) and np.isfinite(z[key]).all()
        n, d = z["nh4"] > 4, z["do"] > 2
        np.testing.assert_array_equal(n, z["v_nh4"])
        np.testing.assert_array_equal(d, z["v_do"])
        return dict(arm=arm, seed=seed, world=world, mode=mode, scale=scale,
                    air=z["air"].sum(axis=1).mean()*.25, nh4=n.sum(axis=1).mean()*15,
                    do=d.sum(axis=1).mean()*15, used=z["used"].mean())


def slopes(x, y):
    local = np.diff(x[1:4])
    if not (local > 0).all():
        return [None]*3
    return [*list(np.diff(y[1:4])/local*1000), np.interp(x[2], x[[1,3]], y[[1,3]]) - y[2]]


def test_pair(pair):
    curves = [pair[pair.arm == arm].sort_values("scale") for arm in ("full","frozen")]
    f, g = curves
    low, high = max(x.air.min() for x in curves), min(x.air.max() for x in curves)
    monotone = all((np.diff(x.air) > 0).all() for x in curves)
    valid = monotone and high-low >= 3000
    out = dict(low=low, high=high, width=high-low, monotone=monotone, eligible=valid)
    points = []
    for metric in ("air","nh4","do"):
        out["native_"+metric] = f.iloc[2][metric] - g.iloc[2][metric]
    for arm, frame in zip(("full","frozen"), curves):
        for k in ("nh4","do"):
            for label, v in zip(("left","right","residual"), slopes(frame.air.to_numpy(),frame[k].to_numpy())):
                out[f"{arm}_{k}_{label}"] = v
    if valid:
        for quantile in (.25,.5,.75):
            air = low+(high-low)*quantile
            delta = {k:np.interp(air, f.air, f[k])-np.interp(air, g.air, g[k]) for k in ("nh4","do")}
            points.append(dict(fraction=quantile, air=air, **delta))
    out["win"] = valid and all(max(v["nh4"],v["do"]) < -1e-10 for v in points)
    return out, points


def verdict(pair):
    per_seed = pair.groupby("seed")
    # A measured failure in either world excludes that seed even when the other is missing.
    wins = int(per_seed.win.all().sum())
    possible = int(per_seed.apply(lambda g: (g.win | ~g.eligible).all(), include_groups=False).sum())
    return dict(wins=wins, possible=possible, fully_eligible=int(per_seed.eligible.all().sum()),
                status="support" if wins>=7 else "fail" if possible<7 else "insufficient")


def main():
    curves = pd.DataFrame(read_point(*j) for j in product(("full","frozen"),range(8),
                         ("v11","past148"),("off","on"),SCALES))
    curves.to_csv(OUT/"curves.csv", index=False)
    groups, points = [], []
    for (world,mode,seed), pair in curves.groupby(["world","mode","seed"]):
        key = dict(world=world,mode=mode,seed=seed)
        row, comparisons = test_pair(pair)
        groups.append(dict(**key,**row))
        points.extend(dict(**key,**p) for p in comparisons)
    pairs = pd.DataFrame(groups)
    pairs.to_csv(OUT/"pairs.csv",index=False)
    pd.DataFrame(points,columns=["world","mode","seed","fraction","air","nh4","do"]).to_csv(OUT/"matched.csv",index=False)
    result = {mode:verdict(g) for mode,g in pairs.groupby("mode")}
    (OUT/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(pairs.groupby(["world","mode"])[["eligible","win"]].sum(),result,sep="\n")


if __name__ == "__main__":
    main()
