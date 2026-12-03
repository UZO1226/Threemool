"""Frozen surrogate-trained encoders and forward prediction of measured violations."""
from pathlib import Path
import csv
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1112"))
from supervised import ROOT, T, features
spec = importlib.util.spec_from_file_location("date_blocks", HERE.parent / "e1121/report.py")
blocks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(blocks)

OUT = Path(os.environ.get("E1180_OUT", ROOT / "e1180"))
TABLES = Path(os.environ.get("E1180_TABLES", HERE))
ARMS = ("trend", "raw", "H", "F")
TIMES = np.arange(12, 73, 12)
ONLINE = Path("/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process/train_val_test_online_dataset.csv")


def observed():
    with np.load(ROOT / "e1150/inputs.npz") as saved:
        days = np.r_[saved["train"], saved["day"]]
        archived = saved["states"]
    assert len(days) == 135 and (days[1:] > days[:-1]).all()
    records = {day: [] for day in days}
    with ONLINE.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            day, time = row["DATETIME"].split()
            if day not in records:
                continue
            clock = pd.Timedelta(time).total_seconds() / 3600
            assert abs(clock - (0.2 + len(records[day]) / 4)) < 1e-8
            values = [float(row[key]) for key in ("NH4", "NO3", "DO_1", "DO_2", "DO_3", "Q_inf", "Temp")]
            air = sum(float(row[f"Q_air_{i}"]) for i in range(1, 6))
            records[day].append([*values, air, clock])
            if day == days[-1] and len(records[day]) == 96:
                break
    series = np.asarray([records[d] for d in days])
    assert series.shape == (135, 96, 9) and np.isfinite(series).all()
    nh = series[..., 0]
    do = series[..., 2:5].max(-1)
    t = TIMES
    current = series[:, t]
    phase = current[..., 8] * (2 * np.pi / 24)
    inf_mean = json.loads((ROOT / "e252/normalizer.json").read_text())["mean"][9]
    x = np.dstack([current[..., :5], current[..., 5] / 1000, current[..., 6] / 10,
                   np.sin(phase), np.cos(phase), np.full_like(phase, inf_mean),
                   series[:, t-1, 7] / 9000, nh[:, t] - nh[:, t-1], nh[:, t] - nh[:, t-4]])
    columns = list(range(9)) + [10, 11, 12]
    np.testing.assert_allclose(x[81:][..., columns], archived[..., columns], rtol=2e-6, atol=2e-6)
    trend = np.dstack([nh[:, t], x[..., 11:], do[:, t], do[:, t]-do[:, t-1], do[:, t]-do[:, t-4]])
    raw = np.dstack([x, trend[..., -2:]])
    flags = np.stack([nh > 4, do > 2], axis=-1)
    future = t[:, None] + np.arange(1, 13)
    y = 15 * flags[:, future].sum(2)
    return days, x.astype("float32"), trend, raw, y, ~flags[:, t]


def forecast(x, y, eligible, bound):
    flat = x.reshape(-1, x.shape[-1])
    prediction = np.empty((54, 6, 2))
    for k in range(2):
        use = eligible[:81, :, k].ravel()
        model = make_pipeline(StandardScaler(), Ridge(alpha=10))
        model.fit(flat[:486][use], y[:81, :, k].ravel()[use])
        prediction[..., k] = model.predict(flat[486:]).clip(0, bound).reshape(54, 6)
    return prediction


def main():
    days, x, trend, raw, y, safe = observed()
    def predict(z):
        duration = forecast(z, y, np.ones_like(safe), 180)
        onset = forecast(z, y > 0, safe, 1)
        return np.stack([duration, onset])
    pred = [predict(trend), predict(raw)]
    per_seed = []
    for arm in ("head", "feasibility"):
        ensemble = []
        for seed in range(32):
            agent = T.new("full", seed)
            ck = torch.load(ROOT / f"e1111/seed{seed}/{arm}_2880.pt", weights_only=True, map_location="cpu")
            agent.encoder.load_state_dict(ck["encoder"])
            agent.encoder.eval()
            with torch.no_grad():
                obs = torch.as_tensor(agent.obs_normalizer(x.reshape(-1, 13)), dtype=torch.float32)
                emb = features(agent.encoder, obs).numpy().reshape(135, 6, -1)
            ensemble.append(predict(np.concatenate([raw, emb], axis=-1)))
        per_seed.append(ensemble)
        pred.append(np.mean(ensemble, axis=0))
    pred = np.asarray(pred)
    assert pred.shape == (4, 2, 54, 6, 2) and np.isfinite(pred).all()
    OUT.mkdir(exist_ok=True, parents=True)
    TABLES.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(OUT / "forecasts.npz", days=days, targets=y, safe=safe, pred=pred,
                        seed_predictions=per_seed, times=TIMES, arms=ARMS)
    levels, contrasts = [], []
    for period, section in (("early", slice(0, 27)), ("late", slice(27, 54))):
        w = blocks.weights(days[81:][section])
        for k, outcome in enumerate(("NH4", "DO")):
            truth = y[81:][section, :, k]
            eligible = safe[81:][section, :, k]
            onset = (truth > 0) & eligible
            losses = []
            for i, arm in enumerate(ARMS):
                mse = ((pred[i, 0, section, :, k] - truth) ** 2).mean(1)
                losses.append(mse)
                brier = np.mean((pred[i, 1, section, :, k][eligible] - onset[eligible]) ** 2)
                levels.append([period, outcome, arm, np.sqrt(mse.mean()), brier, eligible.sum(),
                               onset.sum(), onset.any(1).sum(), (truth > 0).sum(), (truth > 0).any(1).sum()])
            for i, arm in enumerate(ARMS[:-1]):
                draw = w @ (losses[i] - losses[-1])
                contrasts.append([period, outcome, arm, draw[0], *np.percentile(draw[1:], [2.5,97.5])])
    pd.DataFrame(levels, columns=["period","outcome","arm","rmse_minutes","onset_brier","eligible",
                                  "onsets","onset_days","positive_windows","positive_days"]).to_csv(TABLES/"scores.csv", index=False)
    pd.DataFrame(contrasts, columns=["period","outcome","reference","mse_gain","lo","hi"]).to_csv(TABLES/"contrasts.csv", index=False)


if __name__ == "__main__":
    main()
