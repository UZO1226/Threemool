"""Reconstruct fit and backtracking day means for a selected new interior policy."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from interior import candidate_pool
from e276.report import read_run


def paired_days(candidate, baseline, phase, world, scale):
    original = read_run(baseline, phase, world, 0.)
    changed = read_run(candidate, phase, world, scale)
    for key in ("day", "member"):
        np.testing.assert_array_equal(original[key], changed[key])
    for run in (original, changed):
        assert run["nh4"].shape == (60, 95)
        np.testing.assert_array_equal(run["outcomes"][:, 1], 15*(run["nh4"]>4).sum(axis=1))
    before = original["outcomes"]
    difference = changed["outcomes"] - before
    added = (original["nh4"] <= 4) & (changed["nh4"] > 4)
    cleared = (original["nh4"] > 4) & (changed["nh4"] <= 4)
    np.testing.assert_array_equal(15*(added.sum(axis=1)-cleared.sum(axis=1)), difference[:,1])
    dates = np.unique(original["day"])
    assert len(dates) == 12
    rows = []
    for day in dates:
        mask = original["day"] == day
        np.testing.assert_array_equal(np.sort(original["member"][mask]), np.arange(5))
        air, nh, do = difference[mask].mean(axis=0)
        base_air = before[mask, 0].mean()
        saving = -100*air/base_air
        mean_nh4 = (changed["nh4"][mask] - original["nh4"][mask]).mean()
        rows.append(dict(phase=phase, day=day, world=world, scale=scale, base_air=base_air,
                         air=air, saving_pct=saving, nh=nh, do=do, mean_nh4_change=mean_nh4,
                         new_nh4_crossings=int(added[mask].sum()), cleared_nh4_crossings=int(cleared[mask].sum()),
                         strong_pass=saving >= .5 and max(nh, do) <= 0 and mean_nh4 <= .05))
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(table[["air","nh","do"]].mean(), difference.mean(axis=0), atol=1e-10)
    return table


def report(pool, out, seed, method):
    root = out / f"s{seed}" / method
    source = pool / f"s{seed}"
    directions, _, _ = candidate_pool(source, seed)
    with np.load(root / "extra/proposal.npz") as candidate, np.load(root / "direction.npz") as chosen:
        assert chosen["winner"].item() == 8, "The added policy was not selected for historical checking"
        np.testing.assert_array_equal(candidate["coefficient"], chosen["coefficient"])
        assert not any(np.array_equal(d, candidate["coefficient"]) for d in directions)
    rows = []
    observed = [("fit", 1., root / "extra", source / "baseline")]
    for scale in (1., .5, .25):
        filename = "_".join(x.hex() for x in (scale,0.,0.)) + ".npz"
        if all((root/"check"/w/filename).is_file() for w in ("raw","refit")):
            observed.append(("check", scale, root, root))
    for phase, scale, candidate, baseline in observed:
        tables = [paired_days(candidate, baseline, phase, world, scale) for world in ("raw","refit")]
        np.testing.assert_array_equal(tables[0].day, tables[1].day)
        rows.extend(tables)
    return pd.concat(rows, ignore_index=True).assign(seed=seed, method=method)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int, choices=range(10,15))
    parser.add_argument("method", choices=("quadratic","chord"))
    args = parser.parse_args()
    print(report(args.pool, args.out, args.seed, args.method).to_csv(index=False), end="")
