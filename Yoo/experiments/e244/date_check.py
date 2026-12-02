"""Recompute review contrasts with dates as the resampling units."""
import numpy as np
import pandas as pd
from timing import OUT, HERE

rows = []
for world in ("raw", "refit"):
    for split, n in (("train", 108), ("dev", 34)):
        rng = np.random.default_rng(80)
        def read(g, p):
            with np.load(OUT / f"{world}_{split}_{g}_{p}.npz") as z:
                return {k: z[k] for k in z}
        neutral = read(0, 0)["metrics"][1:]
        gate = read(1, 0)
        for phase in (1, -1, 0):
            arm = read(1, phase)
            metrics = arm["metrics"][1:]
            effect = (metrics - gate["metrics"][1:]).mean(0)[:, 1].reshape(n, 5)
            absolute = metrics - neutral
            absolute[:, :, 0] = 100 * (1 - metrics[:, :, 0] / neutral[:, :, 0])
            if phase:
                rng.integers(n, size=(5000, n))  # Preserve the reviewer's draw order.
            starts = rng.integers(n, size=(5000, (n+3)//4))
            blocks = ((starts[:, :, None] + np.arange(4)) % n).reshape(5000, -1)[:, :n]
            boot = absolute.mean(0).reshape(n, 5, 4).mean(1)[blocks].mean(1)
            lo, hi = np.quantile(effect.mean(1)[blocks].mean(1), [.025, .975])
            total = (arm["trace"] - gate["trace"])[:, :, 1].mean()
            between = (arm["flat"] - gate["flat"])[:, :, 1].mean()
            within = ((arm["trace"] - arm["flat"]) - (gate["trace"] - gate["flat"]))[:, :, 1].mean()
            np.testing.assert_allclose(total, within+between, atol=1e-12)
            corr = np.corrcoef(effect.T)[np.triu_indices(5, 1)].mean() if phase else np.nan
            ok = (boot[:, 0]>=1) & (boot[:, 1]<=.05) & (boot[:, 2]<=1860/432) & (boot[:, 3]<=720/432)
            rows.append(dict(world=world, split=split, phase=phase, nh=effect.mean(), lo=lo, hi=hi,
                             corr=corr, abs_pass=ok.mean(), do_lo=np.quantile(boot[:, 3], .025),
                             do_hi=np.quantile(boot[:, 3], .975), total=total, flat=between, within=within,
                             **{f"member{m}": v for m,v in enumerate(effect.mean(0))}))
pd.DataFrame(rows).to_csv(HERE / "date_check.csv", index=False)
