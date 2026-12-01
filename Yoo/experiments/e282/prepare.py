"""Refit only the three oxygen regressions with the sensor-to-tank constraints."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "e35"))
from mapping import legacy_constraints, monotone_constraints, verify
from surrogate_dw import build_arrays

TRAIN = "e139/main/prefix108/prepared"
REFIT = "e198/prefix108/surrogate.pkl"
SOURCE_HASH = {"raw": "16f335fa80ecc0965e2ecc7d47aeb988077626c7c11d7b0fe46f956e58921ab3",
               "refit": "bd7f6c670a5f9ea3f64bcaa3fe0a29b18bc8cf9518c4da81b632eeb001662070"}
DATA_HASH = "8f88945310fc790d7a138fbcd693447a12ae891a9f6cc20b6e95a2d3ac6f9e9b"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(results, folder, world):
    verify()
    file = results / (TRAIN + "/surrogate.pkl" if world == "raw" else REFIT)
    assert digest(file) == SOURCE_HASH[world] and digest(results / TRAIN / "data.pkl") == DATA_HASH
    target = folder / "corrected.pkl"
    manifest = folder / "model.json"
    if manifest.is_file():
        saved = json.loads(manifest.read_text())
        assert saved["source"] == digest(file) and saved["corrected"] == digest(target)
        assert saved["mae"] == digest(folder / "recorded_mae.csv")
        return
    old = pickle.loads(file.read_bytes())
    fixed = {"hi": old["hi"], "models": [row.copy() for row in old["models"]]}
    prepared = pd.read_pickle(results / TRAIN / "data.pkl")
    train = prepared["days"]["train"]
    assert len(train) == 108
    x, y = build_arrays(prepared["data"], train)
    assert x.shape == (108 * 95, 24) and y.shape == (108 * 95, 5)
    validation = {}
    for stage, prefix in (("early", 108), ("late", 148)):
        data = pd.read_pickle(results / f"e139/main/prefix{prefix}/prepared/data.pkl")
        days = data["days"]["val"][20:]
        assert len(days) == 20 and min(days) > max(train)
        validation[stage] = build_arrays(data["data"], days)
    xa = np.concatenate([v[0] for v in validation.values()])
    records = []
    for member in range(5):
        random_state = (0 if world == "raw" else 19800) + member
        ids = np.random.RandomState(random_state).choice(len(x), int(.8 * len(x)), replace=False)
        for j in (2, 3, 4):
            original = old["models"][member][j]
            params = original.get_params()
            np.testing.assert_array_equal(params["monotonic_cst"], legacy_constraints(j))
            assert params["random_state"] == random_state + j
            clone = HistGradientBoostingRegressor(**params).fit(x[ids], y[ids, j])
            np.testing.assert_array_equal(clone.predict(xa), original.predict(xa))
            params["monotonic_cst"] = monotone_constraints(j)
            corrected = HistGradientBoostingRegressor(**params).fit(x[ids], y[ids, j])
            fixed["models"][member][j] = corrected
            selected = xa[::19].copy()
            for col in np.flatnonzero(params["monotonic_cst"]):
                increased = selected.copy()
                increased[:, col] += .25
                assert np.min(corrected.predict(increased) - corrected.predict(selected)) >= -1e-12
            for stage, (features, changes) in validation.items():
                truth = features[:, j] + changes[:, j]
                for name, model in (("legacy", original), ("corrected", corrected)):
                    prediction = np.clip(features[:, j] + model.predict(features), 0, old["hi"][j])
                    records.append(dict(world=world, mapping=name, stage=stage, member=member, sensor=j-1,
                                        n=len(truth), mae=np.mean(np.abs(prediction-truth))))
        assert all(fixed["models"][member][i] is old["models"][member][i] for i in (0, 1))
        print(world, "verified and refit member", member, flush=True)
    partial = target.with_suffix(".partial")
    partial.write_bytes(pickle.dumps(fixed, protocol=pickle.HIGHEST_PROTOCOL))
    partial.replace(target)
    summary = folder / "recorded_mae.csv"
    pd.DataFrame(records).to_csv(summary, index=False)
    metadata = dict(source=digest(file), data=DATA_HASH, corrected=digest(target), mae=digest(summary),
                    identical_replica_predictions=15*len(xa), training_dates=list(train))
    partial = manifest.with_suffix(".partial")
    partial.write_text(json.dumps(metadata, indent=2) + "\n")
    partial.replace(manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("world", choices=["raw", "refit"])
    args = p.parse_args()
    folder = args.results / "e282_sensor_mapping" / args.world
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(args.results, folder, args.world)
