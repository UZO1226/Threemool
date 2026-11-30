"""Sequential postprocessing of paired, recorded-operation NH4 forecasts."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e165"))
import run as e165

OUT = e165.ROOT / "e166/main"
HORIZON = pd.Timedelta(hours=1)
WEIGHT = 0.02


def window_table():
    previous = pd.read_csv(e165.OUT / "predictions.csv", parse_dates=["time"]).set_index("time")
    frame, exo = e165.inputs()
    indices = frame.index.get_indexer(previous.index)
    assert np.all(indices >= 148 * 96) and np.all(indices + 4 < len(frame))
    states = frame[e165.STATE].to_numpy(float)
    zones = frame[e165.ZONES].to_numpy(float)
    tables = []
    for prefix in (108, 148):
        model = e165.Dynamics(e165.checked(prefix, "surrogate.pkl"))
        held = e165.paths(model, states, exo, zones, indices, False)[:, :, -1, 0]
        replay = e165.paths(model, states, exo, zones, indices, True)[:, :, -1, 0]
        table = previous[["nh4", "d15", "observed_end", "process"]].copy()
        table["prefix"] = prefix
        table["spread"] = held.std(axis=1)
        table["held_end"] = held.mean(axis=1)
        table["replay_end"] = replay.mean(axis=1)
        np.testing.assert_allclose(table.observed_end, states[indices + 4, 0])
        if prefix == 108:
            for name in ("spread", "held_end", "replay_end"):
                np.testing.assert_allclose(table[name], previous[name], atol=1e-10)
        tables.append(table.reset_index())
    return pd.concat(tables, ignore_index=True)


def corrections(times, target, spread):
    n = len(times)
    available_at = times + HORIZON
    output = np.zeros((n, 3))
    last = bias = numerator = 0.
    denominator = 1.
    cursor = 0
    for i, now in enumerate(times):
        while cursor < i and available_at[cursor] <= now:
            last = target[cursor]
            bias += WEIGHT * (last - bias)
            numerator = (1 - WEIGHT) * numerator + WEIGHT * spread[cursor] * last
            denominator = (1 - WEIGHT) * denominator + WEIGHT * spread[cursor] ** 2
            cursor += 1
        output[i] = last, bias, spread[i] * numerator / max(denominator, 1e-12)
    return output


def check():
    ts = pd.date_range("2021-10-01", periods=12, freq="15min")
    actual = np.arange(1., 13.)
    spread = np.ones(len(ts))
    corrections_a = corrections(ts, actual, spread)
    np.testing.assert_array_equal(corrections_a[:4], np.zeros((4, 3)))
    np.testing.assert_allclose(corrections_a[4], [1, WEIGHT, WEIGHT])
    np.testing.assert_allclose(corrections_a[5, 1], .02 * .98 + .04)
    actual[5:] += 1000
    np.testing.assert_array_equal(corrections(ts, actual, spread)[:9], corrections_a[:9])


def paired_metrics(table, methods):
    day_codes = (table.time.dt.normalize() - table.time.dt.normalize().min()).dt.days
    errors = (table[methods].sub(table.target, axis=0)).abs()
    sums = errors.groupby(day_codes).sum().to_numpy()
    counts = errors.groupby(day_codes).size().to_numpy()
    days = len(counts)
    assert days in (30, 40)
    draws = np.random.default_rng(0).integers(days, size=(2000, days // 5, 1))
    sampled = ((draws + np.arange(5)) % days).reshape(2000, days)
    mae = sums.sum(axis=0) / counts.sum()
    boot = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)[:, None]
    i = methods.index("ewma")
    bounds = np.quantile(boot[:, [i]] - boot, [.025, .975], axis=0)
    return pd.DataFrame(dict(method=methods, n=len(table), mae=mae, difference=mae[i]-mae,
                             low=bounds[0], high=bounds[1], days=days))


def run():
    tables = []
    summaries = []
    for prefix, source in window_table().groupby("prefix"):
        times = pd.DatetimeIndex(source.time)
        cut = times[0].normalize() + pd.Timedelta(days=10)
        for forecast in ("held_end", "replay_end"):
            table = source.copy()
            table["forecast"] = forecast
            table["target"] = table.observed_end - table[forecast]
            table["zero"] = 0.
            table[["latest", "ewma", "online_spread"]] = corrections(
                times, table.target.to_numpy(), table.spread.to_numpy())
            cols = ["nh4", "d15", "held_end", "spread"]
            fit = times + HORIZON < cut
            reg = make_pipeline(StandardScaler(), Ridge(alpha=1)).fit(table.loc[fit, cols], table.loc[fit, "target"])
            table["local_static"] = np.nan
            table.loc[times >= cut, "local_static"] = reg.predict(table.loc[times >= cut, cols])
            for days in (40, 30):
                subset = table if days == 40 else table.loc[times >= cut]
                methods = ["zero", "process", "latest", "ewma", "online_spread"]
                if days == 30:
                    methods.append("local_static")
                report = paired_metrics(subset, methods)
                summaries.append(report.assign(prefix=prefix, forecast=forecast))
            tables.append(table)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(OUT / "predictions.csv", index=False)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(OUT / "metrics.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    check()
    if len(sys.argv) == 1:
        run()
