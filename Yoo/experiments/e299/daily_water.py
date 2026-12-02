"""Report water deterioration on individual days from paired 15-minute traces."""
import numpy as np
import pandas as pd


def daily_water(path):
    with np.load(path) as trace:
        day, member = trace["day"], trace["member"]
        dates = np.unique(day)
        order = np.lexsort((member, day))
        np.testing.assert_array_equal(day[order], np.repeat(dates, 5))
        np.testing.assert_array_equal(member[order], np.tile(np.arange(5), len(dates)))
        nh = trace["nh4"][order].reshape(len(dates), 5, 95)
        do = trace["max_do"][order].reshape(nh.shape)
        assert np.isfinite(nh).all() and np.isfinite(do).all()
        return pd.DataFrame(dict(nh=(nh > 4).sum(axis=2).mean(axis=1) * 15,
                                 do=(do > 2).sum(axis=2).mean(axis=1) * 15,
                                 mean_nh4=nh.mean(axis=(1, 2))), index=dates)


def summarize_water(root, project, metrics):
    entries = []
    for (stage, seed, world), group in metrics.groupby(["stage", "seed", "world"]):
        rel = f"s{seed}/{stage}/{world}"
        baseline = daily_water(root / "e281_flow_memory" / rel / "baseline.npz")
        for row in group.itertuples(index=False):
            daily = daily_water(root / project / rel / (row.method + ".npz"))
            pd.testing.assert_index_equal(baseline.index, daily.index)
            change = daily - baseline
            if stage in ("early", "late"):
                change = change.iloc[-20:]
            np.testing.assert_allclose(change.mean(), [row.nh, row.do, row.mean_nh4], rtol=0, atol=1e-9)
            failed = (change > [0., 0., .05]).any(axis=1)
            entries.append(dict(stage=stage, seed=seed, world=world, method=row.method,
                                days=len(change), water_failed_days=int(failed.sum()),
                                water_failed_fraction=failed.mean(), worst_nh_minutes=change.nh.max(),
                                worst_do_minutes=change["do"].max()))
    return pd.DataFrame(entries)
