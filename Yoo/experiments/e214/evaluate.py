"""Daily volume, threshold crossings and commanded-volume decomposition for e214."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ("actor", "two_sided", "up_only")
OUTCOMES = ("air", "nh", "do")
ACCOUNT = ("up", "down", "proposed", "high_air", "after_air", "other_air", "starts", "high_steps")


def daily_values(path, dates):
    with np.load(path) as z:
        np.testing.assert_array_equal(z["day"], np.repeat(dates, 5))
        np.testing.assert_array_equal(z["member"], np.tile(range(5), len(dates)))
        air, proposal = z["air"], z["proposal"]
        assert air.shape == (540, 95)
        high = z["before"] > 4
        starts = high & ~np.pad(high[:, :-1], ((0, 0), (1, 0)))
        recent = np.zeros_like(high)
        for k in range(1, 5):
            recent[:, k:] |= high[:, :-k]
        after = ~high & recent
        change = (air - proposal) * .25
        values = [air.sum(1)*.25, (z["nh4"] > 4).sum(1)*15, (z["max_do"] > 2).sum(1)*15,
                  np.maximum(change, 0).sum(1), np.minimum(change, 0).sum(1), proposal.sum(1)*.25,
                  (high*air).sum(1)*.25, (after*air).sum(1)*.25,
                  ((~(high | after))*air).sum(1)*.25, starts.sum(1), high.sum(1)]
        np.testing.assert_allclose(values[0], sum(values[3:6]), rtol=0, atol=1e-7)
        np.testing.assert_allclose(values[0], sum(values[6:9]), rtol=0, atol=1e-7)
        rows = pd.DataFrame(dict(zip((*OUTCOMES, *ACCOUNT), values)))
        return rows.groupby(z["day"]).mean().rename_axis("day")


def run(root):
    dest = root / "e214"
    mask = {}
    for world in ("raw", "refit"):
        with np.load(dest / world / "recorded.npz") as z:
            dates = np.unique(z["day"])
            np.testing.assert_array_equal(z["day"], np.repeat(dates, 5))
            mask[world] = pd.Series(z["hits"].reshape(-1, 5).sum(1), index=dates)
    days = pd.DataFrame(mask).sort_index().rename_axis("day")
    assert len(days) == 108 and days.notna().all().all()
    days["replay_free"] = (days == 0).all(axis=1)
    assert days.replay_free.any()
    frames, rows = [], []
    for world, seed in product(("raw", "refit"), range(10, 15)):
        data = {}
        for arm in ARMS:
            table = daily_values(dest / world / f"s{seed}/{arm}.npz", days.index)
            data[arm] = table
            frames.append(table.reset_index().assign(model=world, seed=seed, arm=arm))
        for label, keep in [("replay", days.index[days.replay_free]), ("all", days.index)]:
            base = data["actor"].loc[keep].mean()
            for arm in ARMS[1:]:
                actual = data[arm].loc[keep].mean()
                diff = actual - base
                passed = dict(less_air=diff.air < -1e-6, nh_ok=diff.nh <= 1e-7, do_ok=diff["do"] <= 1e-7)
                row = dict(model=world, seed=seed, arm=arm, subset=label, days=len(keep),
                           joint=all(passed.values()), pct=100*diff.air/base.air, **passed)
                for prefix, series in [("base", base), ("arm", actual), ("delta", diff)]:
                    row.update({f"{prefix}_{k}": float(v) for k, v in series.items()})
                for prefix, series in [("base", base), ("arm", actual)]:
                    row[prefix+"_event_minutes"] = 15*series.high_steps/series.starts if series.starts else np.nan
                rows.append(row)
    scores = pd.DataFrame(rows)
    flags = ["joint", "less_air", "nh_ok", "do_ok"]
    keys = ["subset", "days", "arm"]
    verdict = scores.groupby([*keys, "seed"])[flags].all().groupby(keys).sum().reset_index()
    for name, table in [("dates", days.reset_index()), ("daily", pd.concat(frames)),
                        ("paired", scores), ("decisions", verdict)]:
        table.to_csv(dest / f"{name}.csv", index=False)
    print(verdict.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
