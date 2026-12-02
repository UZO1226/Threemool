"""Compare registered limits and expected quality at 1% daily-relative saving."""
import numpy as np
import pandas as pd
from replay import DRAWS, HERE, ROOT, RULES

METRICS = ["save", "nh", "nh_min", "do_min"]
LIMITS = np.array([.05, 1860/432, 720/432])


def aggregate():
    rows = []
    arms = [(arm, -1) for arm in RULES] + [
        (arm, seed) for arm in ("full", "frozen") for seed in range(8, 16)]
    for world in ("raw", "refit"):
        for split, n in (("dev", 34), ("train", 108)):
            folder = ROOT / world / split
            with np.load(folder / "neutral_-1.npz") as z:
                ref, days = z["metrics"][0], z["day"]
                np.testing.assert_array_equal(z["metrics"][1:], [ref, ref])
                assert len(set(days)) == n and (ref[..., 0] > 0).all()
            for arm, seed in arms:
                with np.load(folder / f"{arm}_{seed}.npz") as z:
                    for key, val in (("day", days), ("draw", DRAWS), ("member", range(5))):
                        np.testing.assert_array_equal(z[key], val)
                    y = z["metrics"]
                assert y.shape == (3, n, 5, 4) and np.isfinite(y).all()
                delta = y[1:] - ref
                delta[..., 0] = 100 * (1 - y[1:, ..., 0] / ref[..., 0])
                for member, vec in enumerate(delta.mean((0, 1))):
                    save, *quality = vec
                    passed = save >= 1 and np.all(vec[1:] <= LIMITS + 1.e-12)
                    weight = 1 / save if save >= 1 else np.nan
                    rows.append([world, split, member, arm, seed, *vec, passed,
                                 weight, *(np.array(quality) * weight)])
    cells = pd.DataFrame(rows, columns=["world", "split", "member", "arm", "seed", *METRICS,
                         "passed", "probability", "matched_nh", "matched_nh_min", "matched_do_min"])
    cells.to_csv(HERE / "cells.csv", index=False)
    keys = ["world", "split", "member", "seed"]
    full, fixed = [cells[cells.arm == a].set_index(keys) for a in ("full", "frozen")]
    sub = full[["matched_nh", "matched_nh_min", "matched_do_min"]] - fixed[
        ["matched_nh", "matched_nh_min", "matched_do_min"]]
    sub["supported"] = sub.matched_nh.notna()
    sub["improved"] = (sub.matched_nh_min < 0) & (sub.matched_do_min < 0)
    sub.to_csv(HERE / "paired.csv")
    print(cells.query("arm == 'rule03'").groupby(["world", "split"]).passed.sum())
    print(sub.reset_index().query("split == 'dev' and member == 4").groupby("world")[["supported","improved"]].sum())
    both = sub.reset_index().query("split == 'dev' and member == 4").groupby("seed")[["supported","improved"]].all()
    print("jointly supported and jointly improved", both.sum().to_dict())


if __name__ == "__main__":
    aggregate()
