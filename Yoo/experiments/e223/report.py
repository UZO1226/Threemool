"""Score future-informed schedules, keeping missing feasible solutions explicit."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from search import metrics, METRICS


def interval(s):
    if len(s) != 34 or not np.isfinite(s).all():
        return [np.nan, np.nan]
    starts = np.random.default_rng(223).integers(0, len(s), size=(5000, 5))
    ix = ((starts[..., None] + np.arange(7)) % len(s)).reshape(5000, -1)[:, :len(s)]
    return np.quantile(s[ix].mean(1), [.025, .975])


def summarize(root, generations):
    out = root / "e223"
    rows, blocks = [], []
    for w in ("raw", "refit"):
        for m in range(5):
            with np.load(out / w / f"m{m}_g{generations}.npz") as z:
                dates = z["day"]
                ref = z["record"]
                chosen = z["chosen"]
                baseline = metrics(ref)
                before = chosen[..., 0] - ref[..., 0]
                down = before < -1e-6
                reverse = down & (chosen[..., 1] < chosen[..., 3] - 1e-7)
                for arm in ("chosen", "down", "up"):
                    v = metrics(z[arm])
                    valid = (v[:, 1:] <= baseline[:, 1:] + [.05+1e-12, 0., 0.]).all(1)
                    if arm == "chosen":
                        np.testing.assert_array_equal(valid, z["found"])
                    for i, d in enumerate(dates):
                        row = dict(world=w, member=m, day=d, arm=arm, found=z["found"][i],
                                   feasible=valid[i], saving=100*(1-v[i, 0]/baseline[i, 0]),
                                   pilot=m==0 and i%3==0, cuts=down[i].sum(), reverse=reverse[i].sum())
                        for j, k in enumerate(METRICS):
                            row[k] = v[i, j]
                            row[k+"0"] = baseline[i, j]
                        for j, vol in enumerate(z["checkpoints"]):
                            row[f"air_g{(8,16,32)[j]}"] = vol[i] if np.isfinite(vol[i]) else np.nan
                        rows.append(row)
                for j in range(8):
                    slab = before[:, 12*j:12*(j+1)]
                    blocks.append(dict(world=w, member=m, block=j, n_found=z["found"].sum(),
                                       cut_m3=-np.minimum(slab[z["found"]], 0).sum()/4,
                                       added_m3=np.maximum(slab[z["found"]], 0).sum()/4))
    frame = pd.DataFrame(rows)
    frame.to_csv(out / f"cells_g{generations}.csv", index=False)
    pd.DataFrame(blocks).to_csv(out / f"blocks_g{generations}.csv", index=False)
    results = []
    for (w, arm), a in frame.groupby(["world", "arm"]):
        q = a[a.found]
        date_means = q.groupby("day").saving.mean().to_numpy()
        lo, hi = interval(date_means) if len(q)==170 else (np.nan, np.nan)
        results.append(dict(world=w, arm=arm, n=len(q), feasible=int(q.feasible.sum()),
                            saving=q.saving.mean(), volume_saving=100*(1-q.air.sum()/q.air0.sum()),
                            lo=lo, hi=hi, nh_delta=(q.nh-q.nh0).mean(),
                            nh_minutes_delta=(q.nh_minutes-q.nh_minutes0).mean(),
                            do_minutes_delta=(q.do_minutes-q.do_minutes0).mean(),
                            reverse=int(q.reverse.sum()), cuts=int(q.cuts.sum()),
                            pilot_n=q.pilot.sum(), pilot_saving=q[q.pilot].saving.mean(),
                            other_n=(~q.pilot).sum(), other_saving=q[~q.pilot].saving.mean(),
                            passed=len(q)==170 and q.feasible.all() and q.saving.mean()>=5 and lo>0))
    df = pd.DataFrame(results)
    df.to_csv(out / f"summary_g{generations}.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("generations", type=int)
    a = p.parse_args()
    summarize(a.root, a.generations)
