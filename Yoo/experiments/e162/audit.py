"""Audit the fixed NH4 gate at measured DARROW air flows."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Park/code"))
from darrow_env import Dynamics, EXO, STATE, ZONES, NH4_MAX
from min_brake import E15_MARGINS, MinAirBrake

MARGINS = [(upper, margin + 0.1) for upper, margin in E15_MARGINS]
PREP = Path("/home/jio/fcsrl_src/results/e50/prepared")
RAW = Path("/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process")
STATS = ["precision", "recall", "miss_rate", "fpr"]


def read_inputs(prep, raw, check):
    hashes = {"data.pkl": "e997af4fe93e095c1e9c3d06d7559e85b92b3e5643c862c71c5c72149deb1b38",
              "surrogate.pkl": "9fdee8ff0443b79644ca38de022591f3484ef5b918fe9cf89bd1ea34f1750f0b"}
    for name, digest in hashes.items():
        assert hashlib.sha256((prep / name).read_bytes()).hexdigest() == digest
    source = pd.read_pickle(prep / "data.pkl")
    dates = source["days"]["train"][-3:-1] if check else source["days"]["val"]
    assert check or (len(dates), dates[0], dates[-1]) == (40, "2021-11-10", "2021-12-19")
    table = source["data"]
    selected = table.loc[dates[0]:dates[-1]]
    start = table.index.get_loc(selected.index[0]) - 1
    frame = table.iloc[start:start + len(selected) + 1]
    assert len(selected) == 96 * len(dates)
    assert (frame.index.to_series().diff().dropna() == pd.Timedelta(minutes=15)).all()
    raw_names = json.loads((prep / "data_manifest.json").read_text())["raw_sha256"]
    online = raw / "train_val_test_online_dataset.csv"
    inflow = raw / "train_val_test_dynamic_influent.csv"
    for path in (online, inflow):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == raw_names[path.name]
    observed = pd.read_csv(online, sep="\t", parse_dates=["DATETIME"],
                           nrows=start + len(frame)).set_index("DATETIME").loc[frame.index]
    cols = ["NH4", "NO3", "DO_1", "DO_2", "DO_3"] + [f"Q_air_{i}" for i in range(1, 6)]
    np.testing.assert_allclose(frame[STATE + ZONES], observed[cols], rtol=0, atol=1e-12)
    src = pd.read_csv(inflow, sep="\t", skiprows=[1])
    clock = src.Time.to_numpy()
    assert np.all(np.diff(clock) > 0)
    grid = np.arange(start, start + len(frame)) * 15 / 1440
    left = np.searchsorted(clock, grid, side="right") - 1
    assert (clock[left] <= grid).all() and (clock[left + 1] > grid).all()
    causal = frame[EXO].to_numpy(copy=True)
    for j, name in enumerate(EXO[4:], 4):
        values = src[name[4:].upper()].to_numpy()
        np.testing.assert_allclose(frame[name], np.interp(grid, clock, values), atol=1e-9, rtol=0)
        causal[:, j] = values[left]
    return frame, causal, Dynamics(prep / "surrogate.pkl")


def gate(dyn, state, exo, zone, prev):
    features = np.column_stack([state, exo, zone / 1000, prev / 1000])
    estimates = np.stack([np.clip(state[:, 0] + models[0].predict(features), 0, dyn.hi[0])
                          for models in dyn.models])
    scores, raw_votes = [], []
    for omit in range(len(estimates)):
        group = np.delete(estimates, omit, axis=0)
        mean, sd = group.mean(axis=0), group.std(axis=0)
        margin = np.select([sd < upper for upper, _ in MARGINS], [m for _, m in MARGINS])
        scores.append(mean + margin > NH4_MAX)
        raw_votes.append(mean > NH4_MAX)
    return np.stack(scores), np.stack(raw_votes)


def verify(dyn, states, exo, zones):
    brake = MinAirBrake(dyn, 3.5, margins=MARGINS)
    # A batch for each actual, continuous flow, including near-threshold training states.
    order = np.argsort(abs(states[1:, 0] - 3.75))[:8] + 1
    for i in order:
        ids = np.repeat(i, 5)
        total = zones[i].sum()
        brake.grid = np.array([total])
        env = SimpleNamespace(t=0, member=np.arange(5), prev_zone=zones[ids - 1],
                              x={"frac": (zones[ids] / total)[:, None], "exo": exo[ids, None]})
        native = ~brake._adaptive_ok(states[ids], env)[:, 0]
        copied, _ = gate(dyn, states[i:i+1], exo[i:i+1], zones[i:i+1], zones[i-1:i])
        np.testing.assert_array_equal(native, copied[:, 0])


def forecast(dyn, state, exo, zones, idx, horizon, replay):
    paths = []
    for member in range(dyn.n_members):
        current = state[idx].copy()
        previous = zones[idx-1]
        path = []
        for k in range(horizon):
            action = zones[idx+k] if replay else zones[idx]
            current = dyn.step(current, exo[idx], action, previous, np.full(len(idx), member))
            path.append(current[:, 0])
            previous = action
        paths.append(np.column_stack(path))
    return np.mean(paths, axis=0)


def rates(counts):
    tp, fp, fn, tn = counts.T
    numer = np.stack([tp, tp, fn, fp], axis=-1)
    denom = np.stack([tp+fp, tp+fn, tp+fn, fp+tn], axis=-1)
    return np.divide(numer, denom, out=np.full(numer.shape, np.nan), where=denom > 0)


def daily_counts(days, truth, pred, day_count):
    categories = np.select([truth & pred, ~truth & pred, truth & ~pred], [0, 1, 2], default=3)
    counts = np.bincount(days * 4 + categories, minlength=day_count * 4).reshape(-1, 4)
    if not len(truth):
        return counts
    tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[False, True]).ravel()
    np.testing.assert_array_equal(counts.sum(axis=0), [tp, fp, fn, tn])
    return counts


def analysis(args):
    check = args.mode == "check"
    frame, causal, dyn = read_inputs(args.prep, args.raw, check)
    state, exo, zone = [frame[cols].to_numpy(float) for cols in (STATE, EXO, ZONES)]
    if check:
        verify(dyn, state, exo, zone)
    idx = np.arange(1, len(frame) - 1)
    day = pd.factorize(frame.index[idx].date)[0]
    nd = day.max() + 1
    offsets = np.random.default_rng(0).integers(nd, size=(10000, int(np.ceil(nd/5))))
    blocks = ((offsets[:, :, None] + np.arange(5)) % nd).reshape(10000, -1)[:, :nd]
    alarm, raw = gate(dyn, state[idx], exo[idx], zone[idx], zone[idx-1])
    causal_alarm, _ = gate(dyn, state[idx], causal[idx], zone[idx], zone[idx-1])
    initial = state[idx, 0]
    slope = initial - state[idx-1, 0]
    actual = state[idx+1, 0] > NH4_MAX
    results, intervals = [], []
    estimates = {}
    def score(cohort, method, lead, mask, truth, decision, mae=np.nan):
        counts = daily_counts(day[:len(mask)][mask], truth[mask], decision[mask], nd)
        total = counts.sum(axis=0)
        point = rates(total)
        results.append(dict(cohort=cohort, method=method, minutes=lead, n=int(total.sum()),
                            **dict(zip(["tp", "fp", "fn", "tn"], total)),
                            **dict(zip(STATS, point)), endpoint_mae=mae))
        if cohort == "new" and lead == 15 and method in ("park", "trend"):
            estimates[method] = (point, rates(counts[blocks].sum(axis=1)))
    methods = {"park": alarm.sum(axis=0) >= 3, "park_asof": causal_alarm.sum(axis=0) >= 3,
               "park_no_margin": raw.sum(axis=0) >= 3, "hold_nh4": initial > NH4_MAX,
               "trend": initial + slope > NH4_MAX}
    methods.update({f"omit_{i}": pred for i, pred in enumerate(alarm)})
    for name, mask in [("new", initial <= NH4_MAX), ("ongoing", initial > NH4_MAX)]:
        for method, pred in methods.items():
            score(name, method, 15, mask, actual, pred)
    park, trend = estimates["park"], estimates["trend"]
    for name, (pt, boot) in [("park", park), ("trend", trend),
                             ("park_minus_trend", (park[0]-trend[0], park[1]-trend[1]))]:
        for j, metric in enumerate(STATS):
            valid = boot[:, j][np.isfinite(boot[:, j])]
            bounds = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
            intervals.append(dict(method=name, metric=metric, value=pt[j], low=bounds[0],
                                  high=bounds[1], valid_bootstrap=len(valid)))
    # Retain all eligible starts separately for each length, including the final partial hour.
    for h in range(1, 5):
        ii = np.arange(1, len(frame) - h)
        current = state[ii, 0]
        truth = np.column_stack([state[ii+k, 0] for k in range(1, h+1)])
        held = forecast(dyn, state, causal, zone, ii, h, False)
        replay = forecast(dyn, state, causal, zone, ii, h, True)
        np.testing.assert_array_equal(held[:, 0], replay[:, 0])
        paths = {"hold_air": held, "logged_air": replay,
                 "persistence": np.tile(current[:, None], (1, h)),
                 "linear": np.maximum(0, current[:, None] + slope[:len(ii), None]*np.arange(1, h+1))}
        for method, path in paths.items():
            mask = current <= NH4_MAX
            mae = np.abs(path[mask, -1] - truth[mask, -1]).mean()
            score("new_within", method, 15*h, mask, truth.max(axis=1) > NH4_MAX,
                  path.max(axis=1) > NH4_MAX, mae)
    if check:
        print("Training-only source alignment, 40 native gate comparisons, horizons and confusion counts verified.")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(results).to_csv(args.out / "metrics.csv", index=False)
        pd.DataFrame(intervals).to_csv(args.out / "intervals.csv", index=False)
        pd.DataFrame({"time":frame.index[idx], "nh4":initial, "next_nh4":state[idx+1, 0],
                      "votes":alarm.sum(axis=0), **methods}).to_csv(args.out / "decisions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "run"])
    parser.add_argument("--prep", type=Path, default=PREP)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=Path("/home/jio/fcsrl_src/results/e162/main"))
    analysis(parser.parse_args())
