"""Partition measured airflow volume relative to neutral at the deployed intervention boundaries."""
import numpy as np

from profiles import PROFILES, STARTS


def partition(run, base, selected, days, keep, seed, stage, world, method):
    rows = []
    np.testing.assert_array_equal(run["day"], np.repeat(days,5))
    np.testing.assert_array_equal(run["member"], np.tile(np.arange(5),len(days)))
    for key in ("day","member"):
        np.testing.assert_array_equal(run[key],base[key])
    signals = {key: (run[key], base[key]) for key in ("air","nh4","max_do")}
    scales = run["scale"]
    for i in np.flatnonzero(keep):
        start = STARTS[(selected[i] - 1)//3] if selected[i] else 95
        block = slice(5*i,5*i+5)
        expected = np.full(95,1000)
        if selected[i]:
            expected[start:start+12] = np.repeat(PROFILES[1 + (selected[i]-1)%3],6)
        np.testing.assert_array_equal(scales[block],np.tile(expected,(5,1)))
        for a, b in signals.values():
            np.testing.assert_array_equal(a[block,:start],b[block,:start])
        air, neutral = signals["air"]
        diff = .25 * (neutral[block] - air[block])
        during = diff[:,start:start+12].sum(axis=1).mean()
        after = diff[:,start+12:].sum(axis=1).mean()
        total = diff.sum(axis=1).mean()
        np.testing.assert_allclose(total, during+after, rtol=0, atol=1e-9)
        failure = bool(selected[i] and total <= 0)
        rows.append(dict(seed=seed, stage=stage, world=world, method=method, day=days[i], code=selected[i],
                         start_interval=start if selected[i] else -1,
                         during_m3=during, after_m3=after, total_m3=total, no_saving=failure,
                         no_saving_during=failure and during<=0, offset_after=failure and during>0))
    assert sum(row["no_saving"] for row in rows) == sum(row["no_saving_during"]+row["offset_after"] for row in rows)
    return rows
