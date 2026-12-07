"""Contrast current NH4 and its one-hour history as predictors of threshold crossing."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e704"))
from replay import FREQUENCY, read_transfers


def windows(data, raw):
    rows = []
    for stage, days in data["days"].items():
        for day in days:
            g = data["data"].loc[day]
            signal = raw.NH4.reindex(g.index).to_numpy()
            for t in range(4, len(signal) - 4, 4):
                section = slice(t - 4, t + 5)
                values = signal[section]
                if not np.isfinite(values).all() or not 2 <= values[4] <= 4:
                    continue
                assert (g.index[section].to_series().diff().iloc[1:] == FREQUENCY).all()
                np.testing.assert_allclose(values, g.nh4.iloc[section], rtol=0, atol=1e-9)
                rows.append((stage, day, str(g.index[t]), values[4], values[4] - values[0],
                             int(values[5:].max() > 4)))
    return pd.DataFrame(rows, columns=["stage", "day", "time", "nh4", "change", "cross"])


def metrics(y, p, threshold):
    alert = p >= threshold
    tp, fp = (alert & y).sum(), (alert & ~y).sum()
    fn, tn = (~alert & y).sum(), (~alert & ~y).sum()
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, recall=tp / (tp + fn), fpr=fp / (fp + tn),
                ap=average_precision_score(y, p), brier=np.square(y - p).mean())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("online", type=Path)
    args = cli.parse_args()
    raw, _, _ = read_transfers(args.online)
    data = pd.read_pickle(args.root / "e139/main/prefix108/prepared/data.pkl")
    frame = windows(data, raw)
    fit = frame.stage.eq("train")
    assert frame.loc[fit, "day"].max() < frame.loc[~fit, "day"].min()
    results = []
    for name, features in [("level", ["nh4"]), ("history", ["nh4", "change"])]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
        model.fit(frame.loc[fit, features], frame.loc[fit, "cross"])
        frame[name] = model.predict_proba(frame[features])[:, 1]
        pos = np.sort(frame.loc[fit & frame.cross.eq(1), name])
        threshold = pos[len(pos) - int(np.ceil(.90 * len(pos)))]
        for stage, g in frame.groupby("stage"):
            r = metrics(g.cross.to_numpy(bool), g[name].to_numpy(), threshold)
            assert stage != "train" or r["recall"] >= .9
            results.append(dict(stage=stage, model=name, windows=len(g), days=g.day.nunique(),
                                positive_days=g.loc[g.cross.eq(1), "day"].nunique(),
                                threshold=threshold, **r))
    val = frame.loc[~fit].reset_index(drop=True)
    groups = list(val.groupby("day").indices.values())
    rng = np.random.default_rng(707)
    deltas = []
    for _ in range(2000):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        y = val.cross.to_numpy()[idx]
        if np.unique(y).size == 2:
            deltas.append(average_precision_score(y, val.history.to_numpy()[idx]) -
                          average_precision_score(y, val.level.to_numpy()[idx]))
    frame.to_csv(HERE / "predictions.csv", index=False)
    summary = pd.DataFrame(results)
    summary.to_csv(HERE / "summary.csv", index=False)
    interval = np.quantile(deltas, [.025, .975])
    pd.DataFrame([dict(valid=len(deltas), low=interval[0], high=interval[1])]).to_csv(
        HERE / "ap_difference_bootstrap.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print("paired day bootstrap AP difference interval", interval)


if __name__ == "__main__":
    main()
