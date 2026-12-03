"""Reconstruct common-air point effects from published e139 values and explicit mixtures."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
dest = Path(os.getenv("E1181_TABLES",here))
raw = Path(os.getenv("E1181_OUT","/home/jio/fcsrl_src/results/e1181"))
original = pd.read_csv(here.parent/"e139/operating_points.csv")
levels = pd.read_csv(dest/"levels.csv")
table = pd.read_csv(dest/"contrasts.csv")
metrics = ["nh4_min","nh4_excess","do_min"]
for (p,seed), group in levels.groupby(["prefix","seed"]):
    subset = original.query("prefix==@p and seed==@seed")
    lo = subset.groupby("arm").air_m3.min().max()
    hi = subset.groupby("arm").air_m3.max().min()
    np.testing.assert_allclose(group.low,lo)
    np.testing.assert_allclose(group.high,hi)
    if hi <= lo:
        assert group[metrics].isna().all().all()
        continue
    for row in group.itertuples():
        pts = subset[subset.arm==row.arm].groupby("air_m3")[metrics].mean().sort_index()
        air = pts.index.values
        water = pts.to_numpy()
        values = []
        for target in np.linspace(lo,hi,21):
            upper = np.searchsorted(air,target)
            if target == air[upper]:
                v = water[upper]
            else:
                frac = (target-air[upper-1])/(air[upper]-air[upper-1])
                v = (1-frac)*water[upper-1] + frac*water[upper]
            values.append(v)
        np.testing.assert_allclose(np.mean(values,axis=0),[getattr(row,m) for m in metrics],atol=1e-8)
for p in (108,148):
    with np.load(raw/f"prefix{p}.npz") as data:
        draw = data["draws"]
        np.testing.assert_allclose(draw[:,4], draw[:,2]-draw[:,3],atol=1e-9)
        frame = table[(table.prefix==p) & (table.effect=="interaction")]
        ok = np.isfinite(draw[:,4,0])
        if ok.any():
            np.testing.assert_allclose(frame[["lo","hi"]].to_numpy().T,np.percentile(draw[ok,4],[2.5,97.5],axis=0))
print("All ten seed ranges, common-air mixtures from prior published points, interaction identities and interval bounds checked.")
