"""Check historical zone transfers with measured starts and recorded plant inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e30"))
from darrow_env import Dynamics, EXO, STATE, ZONES

RAW_ZONES = [f"Q_air_{i}" for i in range(1, 6)]
RAW_STATE = ["NH4", "NO3", "DO_1", "DO_2", "DO_3"]
FREQUENCY = pd.Timedelta(minutes=15)


def read_transfers(path):
    manifest = json.loads((HERE.parent / "e30/data_manifest.json").read_text())
    crlf = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    assert hashlib.sha256(crlf).hexdigest() == manifest["raw_sha256"][path.name]
    frame = pd.read_csv(path, sep="\t", parse_dates=["DATETIME"]).set_index("DATETIME")
    z = frame[RAW_ZONES]
    total = z.shift().sum(axis=1, min_count=5)
    delta = z.diff().div(total.where(total > 0), axis=0)
    same_day = frame.index.normalize() == frame.index.to_series().shift().dt.normalize()
    valid = (frame.index.to_series().diff() == FREQUENCY) & same_day
    valid &= z.ge(0).all(axis=1) & z.shift().ge(0).all(axis=1)
    steady = valid & delta.sum(axis=1, min_count=5).abs().le(.01)
    move = steady & delta.iloc[:, 2].le(-.01) & delta.iloc[:, 3].ge(.01)
    move &= delta.iloc[:, [0, 1, 4]].abs().le(.005).all(axis=1)
    training = frame.index.strftime("%Y-%m-%d").isin(manifest["splits"]["train"])
    assert (move & training).sum() == 201
    quiet = steady & delta.abs().le(.01).all(axis=1)
    return frame, move, quiet


def sample_windows(data, raw, move, quiet):
    windows = []
    for split, dates in data["days"].items():
        for day in dates:
            f = data["data"].loc[day]
            r = raw.reindex(f.index)
            moves = move.reindex(f.index).fillna(False).to_numpy(bool)
            stable = quiet.reindex(f.index).fillna(False).to_numpy(bool)
            state = f[STATE].to_numpy()
            measured = r[RAW_STATE + RAW_ZONES].to_numpy()
            complete = np.isfinite(measured).all(axis=1)
            np.testing.assert_allclose(f[STATE + ZONES].to_numpy()[complete], measured[complete],
                                       rtol=0, atol=1e-9)
            complete &= np.isfinite(f[EXO].to_numpy()).all(axis=1)
            adjacent = (f.index.to_series().diff() == FREQUENCY).to_numpy()
            eligible = [t for t in range(5, len(f) - 12)
                        if complete[t - 5:t + 13].all() and adjacent[t - 4:t + 13].all()]
            for t in eligible:
                if not moves[t]:
                    continue
                key = str(f.index[t])
                windows.append((split, day, key, "transfer", t))
                controls = [j for j in eligible if abs(j - t) > 17 and stable[j]
                            and not moves[j - 5:j + 13].any()]
                if controls:
                    j = min(controls, key=lambda j: (abs(j - t), abs(state[j, 0] - state[t, 0]), j))
                    windows.append((split, day, key, "control", j))
    return pd.DataFrame(windows, columns=["split", "day", "pair", "kind", "t"])


def pack(data, windows):
    def get(cols):
        return np.stack([data.loc[row.day].iloc[row.t - 5:row.t + 13][cols].to_numpy()
                         for row in windows.itertuples()])
    return get(STATE), get(EXO), get(ZONES)


def simulate(dyn, truth, exo, zone):
    size, _, channels = truth.shape
    m = dyn.n_members
    members = np.tile(np.arange(m), size)

    def repeat(a):
        return np.repeat(a, m, axis=0)

    def step(state, i):
        return dyn.step(state, repeat(exo[:, i]), repeat(zone[:, i]), repeat(zone[:, i - 1]), members)

    def nh4(state):
        return state.reshape(size, m, channels)[:, :, 0].mean(axis=1)

    errors = [truth[:, i + 1, 0] - nh4(step(repeat(truth[:, i]), i)) for i in range(1, 5)]
    bias = np.median(errors, axis=0)
    state = repeat(truth[:, 5])
    free, local = [], []
    for i in range(5, 17):
        state = step(state, i)
        free.append(nh4(state))
        local.append(nh4(step(repeat(truth[:, i]), i)))
    free, local = np.array(free).T, np.array(local).T
    np.testing.assert_array_equal(free[:, 0], local[:, 0])
    corrected = np.maximum(0, free + bias[:, None] * np.minimum(np.arange(1, 13), 4))
    return {"recursive": free, "recent_error": corrected, "last_step_measured": local,
            "persistence": np.repeat(truth[:, 5, 0, None], 12, axis=1)}


def score(windows, predictions, target, start, world):
    rows = []
    for method, forecast in predictions.items():
        for h in (1, 4, 12):
            result = windows.copy()
            actual, pred = target[:, h-1], forecast[:, h-1]
            error = pred - actual
            assert np.isfinite(error).all()
            result = result.assign(world=world, method=method, minutes=15*h,
                                   observed=actual, predicted=pred, start=start, mae=abs(error),
                                   bias=error, miss=((actual > 4) & (pred <= 4)).astype(int),
                                   false_alarm=((actual <= 4) & (pred > 4)).astype(int),
                                   wrong=((pred > 4) != (actual > 4)).astype(int))
            duration_error = ((forecast[:, :h] > 4).sum(1) - (target[:, :h] > 4).sum(1)) * 15
            result["duration_mae"] = abs(duration_error)
            rows.append(result)
    return pd.concat(rows, ignore_index=True)


def summarize(frame):
    group = ["split", "kind", "world", "method", "minutes"]
    metrics = ["mae", "bias", "miss", "false_alarm", "wrong", "duration_mae"]
    days = frame.groupby(group + ["day"])[metrics].mean()
    counts = frame.groupby(group).agg(n_windows=("pair", "size"), n_days=("day", "nunique"))
    return counts.join(days.groupby(group).mean()).reset_index()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("online", type=Path)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    prepared = args.root / "e139/main/prefix108/prepared"
    data = pd.read_pickle(prepared / "data.pkl")
    assert [len(data["days"][k]) for k in ("train", "val")] == [108, 40]
    raw, move, quiet = read_transfers(args.online)
    windows = sample_windows(data, raw, move, quiet)
    if args.smoke:
        windows = windows.iloc[:3]
    truth, exo, zone = pack(data["data"], windows)
    rows = []
    for world, path in [("raw", prepared / "surrogate.pkl"), ("refit", args.root / "e198/prefix108/surrogate.pkl")]:
        dyn = Dynamics(path)
        pred = simulate(dyn, truth, exo, zone)
        if args.smoke:
            alone = simulate(dyn, truth[:1], exo[:1], zone[:1])
            for k in pred:
                np.testing.assert_allclose(alone[k][0], pred[k][0], atol=1e-12)
            changed = truth.copy()
            changed[:, 6:, 0] += 1
            perturbed = simulate(dyn, changed, exo, zone)
            for k in ("recursive", "recent_error", "persistence"):
                np.testing.assert_array_equal(pred[k], perturbed[k])
        rows.append(score(windows, pred, truth[:, 6:18, 0], truth[:, 5, 0], world))
    if args.smoke:
        print("Single-window replay, time indexing and future sensor isolation passed")
        return
    frame = pd.concat(rows, ignore_index=True)
    paired = windows.loc[windows.kind == "control", "pair"]
    transfer = frame[frame.kind == "transfer"]
    baseline = transfer[transfer.method != "recent_error"]
    corrected = transfer[transfer.method.isin(["recursive", "recent_error", "persistence"])]
    matched = frame[frame.pair.isin(paired)]
    logs = args.root / "e704_measured_redistribution"
    logs.mkdir(parents=True, exist_ok=True)
    frame.to_csv(logs / "forecasts.csv.gz", index=False, compression={"method":"gzip", "mtime":0})
    windows.to_csv(HERE / "windows.csv", index=False)
    for dirname, subset in [("e704", baseline), ("e705", corrected), ("e706", matched)]:
        summarize(subset).to_csv(HERE.parent / dirname / "summary.csv", index=False)
    print(windows.groupby(["split", "kind"]).agg(windows=("pair", "size"), days=("day", "nunique")))


if __name__ == "__main__":
    main()
