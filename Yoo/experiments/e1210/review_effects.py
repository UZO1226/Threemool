"""Reconstruct the review contrasts and actuator statistics from raw e1210 samples."""
from pathlib import Path
import runpy
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = Path("/home/jio/fcsrl_src/results/e1210")
weights = runpy.run_path(str(here.parent / "e1121/report.py"))["weights"]
rows = []
for world in ("v11", "past148"):
    daily, components = [], []
    for seed in range(8):
        with np.load(root / f"{world}_{seed}.npz") as z:
            v = z["values"]
            dates = z["days"]
        controls = v[[0, 3, 6], ..., :3]
        if seed == 0:
            first = controls.copy()
        np.testing.assert_array_equal(controls, first)
        np.testing.assert_array_equal(controls[0], controls[1])
        air, nh, do = v[..., :3].transpose(3, 0, 1, 2)
        measures = np.stack([air.sum(-1)/4, (nh>4).sum(-1)*15, (do>2).sum(-1)*15], axis=-1)
        daily.append(measures.reshape(7, 33, 5, 3).mean(2))
        a, r = air[[2,5]], v[[2,5],:,:,4]
        components.append(np.stack([r.mean((1,2)), (r<0).mean((1,2)), (a<1e-6).mean((1,2)), (a>9000-1e-6).mean((1,2))], axis=1))
    print(world, "mean residual, negative, lower and upper action rates", np.mean(components, axis=0))
    d = np.stack(daily)
    print("NH4 increases per seed", (d[:,[2,5],:,1]-d[:,[0,3],:,1]).mean(-1).round().T)
    seed_draws = np.vstack([np.arange(8), np.random.default_rng(198).integers(8,size=(399,8))])
    draws = np.stack([np.einsum("sadk,d->ak", d[seeds], w)/8 for seeds,w in zip(seed_draws, weights(dates))])
    for a,b,label in [(2,0,"full_native-prior"),(5,3,"frozen_native-prior"),(0,6,"prior-record"),(2,5,"full-frozen_native"),(1,4,"full-frozen_half")]:
        delta = draws[:,a]-draws[:,b]
        for k,metric in enumerate(("air_m3","nh4_min","do_min")):
            rows.append([world,label,metric,delta[0,k],*np.quantile(delta[1:,k],[.025,.975])])
out = pd.DataFrame(rows, columns=["world","contrast","metric","delta","lo","hi"])
out.to_csv(here/"review_contrasts.csv", index=False)
print(out.round(2).to_string(index=False))
