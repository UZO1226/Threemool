"""Reintegrate all trace endpoints and verify the operational two-edit allowance."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e500"))
from verify import integrate, verify

METHODS = ("parent", "plain", "edit", "rank")
PROJECT = "e511_calibrated_two_edits"


def audit(root):
    verify(root, HERE, PROJECT, METHODS, tuple(("parent", m) for m in METHODS[1:]))
    d = pd.read_csv(HERE/"decisions.csv")
    keys = ["seed", "stage", "world", "day", "member"]
    ref = d[d.method == "parent"].set_index(keys).sort_index()
    for m in METHODS:
        cell = d[d.method == m].set_index(keys).sort_index()
        np.testing.assert_array_equal(cell.index, ref.index)
        np.testing.assert_array_equal(cell.reference, ref.chosen)
        counts = [int(a ^ b).bit_count() for a, b in zip(cell.reference, cell.chosen)]
        np.testing.assert_array_equal(counts, cell.edits)
        assert max(counts) <= 2 and all(int(a).bit_count() <= 3 for a in cell.chosen)
    errors = pd.read_csv(HERE/"errors.csv")
    candidates = keys+["depth", "end"]
    plain = errors.query("method=='plain'").set_index(candidates).sort_index()
    assert plain.index.is_unique
    for method in ("edit", "rank"):
        err = errors[errors.method == method].set_index(candidates).sort_index()
        np.testing.assert_array_equal(err.index, plain.index)
        np.testing.assert_array_equal(err[["mask","parent"]], plain[["mask","parent"]])
        assert np.isfinite(err[["air","nh","do","mean_nh"]]).all().all()
    days = []
    for seed in range(10, 15):
        for stage in ("fit", "check"):
            for world in ("raw", "refit"):
                with np.load(root/"e325_overnight"/f"s{seed}"/stage/world/"neutral.npz") as f:
                    dates = f["day"]
                    neutral = np.stack([f[k] for k in ("air","nh4","max_do")], axis=-1)
                for method in METHODS:
                    with np.load(root/PROJECT/f"s{seed}"/f"{stage}_{world}_{method}.npz") as f:
                        np.testing.assert_array_equal(f["day"], dates)
                        trace = f["trace"]
                    for date in np.unique(dates):
                        r = dates == date
                        assert r.sum() == 5
                        for end in (95, 120):
                            delta = integrate(trace[r], end)-integrate(neutral[r], end)
                            days.append(dict(seed=seed, stage=stage, world=world, method=method, day=date,
                                             end=end, air_m3=delta[0], nh=delta[1], do=delta[2], mean_nh=delta[3],
                                             safe=(delta[1:] <= np.array([0., 0., .05])+1e-9).all()))
    pd.DataFrame(days).to_csv(HERE/"daily.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    audit(p.parse_args().root)
