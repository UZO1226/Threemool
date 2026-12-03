"""Reintegrate period and date results and check the timing of third-high decisions."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e500"))
from verify import verify, integrate

PROJECT = "e506_conditional_third_delivery"
METHODS = ("two", "three", "rising", "water")


def daily_results(root):
    results = []
    for seed in range(10, 15):
        for stage in ("fit", "check"):
            for world in ("raw", "refit"):
                name = f"{stage}_{world}"
                with np.load(root / "e325_overnight" / f"s{seed}" / stage / world / "neutral.npz") as f:
                    day = f["day"]
                    neutral = np.stack([f[k] for k in ("air", "nh4", "max_do")], axis=-1)
                with np.load(root / "e416_four_flow_choices" / f"s{seed}" / f"{name}.npz") as f:
                    code = f["code"]
                    np.testing.assert_array_equal(day, f["day"])
                registry = {}
                for method in METHODS:
                    with np.load(root / PROJECT / f"s{seed}" / f"{name}_{method}.npz") as f:
                        mask, trace = f["mask"], f["trace"]
                        np.testing.assert_array_equal(day, f["day"])
                    registry[method] = mask
                    extra = np.array([int(m).bit_count() == 3 for m in mask])
                    assert not extra[code == 0].any()
                    for date in np.unique(day):
                        r = np.flatnonzero(day == date)
                        assert len(r) == 5
                        for end in (95, 120):
                            delta = integrate(trace[r], end)-integrate(neutral[r], end)
                            results.append(dict(seed=seed, stage=stage, world=world, method=method, day=date,
                                                end=end, extra=int(extra[r].sum()), air_m3=delta[0], nh=delta[1],
                                                do=delta[2], mean_nh=delta[3],
                                                safe=(delta[1:] <= np.array([0., 0., .05])+1e-9).all()))
                    if method == "rising":
                        active = np.flatnonzero(code > 0)
                        step = 14+6*((code[active]-1)//3)
                        rise = (trace[active, step, 1].astype(np.float32) >
                                trace[active, step-1, 1].astype(np.float32))
                        np.testing.assert_array_equal(mask[active], np.where(rise, registry["three"][active],
                                                                           registry["two"][active]))
                assert ((registry["water"] == registry["two"]) | (registry["water"] == registry["three"])).all()
    pd.DataFrame(results).to_csv(HERE / "daily.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    verify(root, HERE, PROJECT, METHODS, (("two", "three"), ("two", "rising"), ("two", "water")))
    daily_results(root)
