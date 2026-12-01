"""Fit the three prespecified binary gates and replay their held-out choices."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

MODELS = ("raw", "interpolated")
FEATURES = ("obs", "random_z", "z")
POLICIES = ("keep", "cut", *FEATURES)
OUTCOMES = ("air", "nh_minutes", "do_minutes")
KEY = ["day", "member", "t"]


def load_cell(source, features, prefix, seed):
    frames = []
    blocks = {name: [] for name in FEATURES}
    for model in MODELS:
        key = f"{prefix}_{seed}_{model}"
        pairs = pd.read_csv(source / (key + ".csv"), float_precision="round_trip")
        base = pairs[pairs.arm == "base"].set_index(KEY, verify_integrity=True)
        down = pairs[pairs.arm == "down"].set_index(KEY, verify_integrity=True).loc[base.index]
        assert len(base) == 200 and len(down) == 200
        frame = base.index.to_frame(index=False).assign(model=model)
        with np.load(features / (key + ".npz")) as f:
            for col in KEY:
                np.testing.assert_array_equal(f[col], frame[col])
            np.testing.assert_array_equal(base.proposed, f["proposed"])
            blocks["obs"].append(np.column_stack([f["obs"], f["proposed"]]))
            for name in ("random_z", "z"):
                blocks[name].append(f[name])
        frame["base_air"] = base.air.to_numpy()
        for col in OUTCOMES:
            frame["delta_" + col] = (down[col] - base[col]).to_numpy()
        frames.append(frame)
    d = pd.concat(frames, ignore_index=True)
    assert d.groupby(KEY).model.nunique().eq(2).all()
    local = (d.delta_air <= -1) & (d.delta_nh_minutes <= 0) & (d.delta_do_minutes <= 0)
    d["label"] = d.assign(local=local).groupby(KEY).local.transform("all")
    return d, {name: np.concatenate(parts) for name, parts in blocks.items()}


def fit_cell(source, features, prefix, seed):
    d, blocks = load_cell(source, features, prefix, seed)
    days = sorted(d.day.unique())
    assert len(days) == 40 and days[19] < days[20]
    train = (d.day <= days[19]).to_numpy()
    assert train.sum() == (~train).sum() == 200
    transformed, scalers = {}, {}
    for name, block in blocks.items():
        scaler = StandardScaler().fit(block[train])
        scalers[name] = scaler
        transformed[name] = scaler.transform(block) / np.sqrt(block.shape[1])
    models = {}
    pred = d.loc[~train].copy()
    pred["prefix"], pred["seed"] = prefix, seed
    output = []
    for name in POLICIES:
        result = pred.copy()
        result["policy"] = name
        if name in FEATURES:
            x = transformed["obs"]
            if name != "obs":
                x = np.column_stack([x, transformed[name]])
            reg = Ridge(alpha=.1 * train.sum(), solver="svd").fit(x[train], d.label[train].astype(int))
            threshold = np.quantile(reg.predict(x[train]), .75)
            score = reg.predict(x[~train])
            result["score"], result["threshold"] = score, threshold
            result["chosen"] = score > threshold
            models[name] = (reg, threshold)
        else:
            result["threshold"] = .5
            result["score"] = float(name == "cut")
            result["chosen"] = name == "cut"
        output.append(result)
    joblib.dump(dict(models=models, scalers=scalers, train_dates=days[:20]),
                features / f"gate_{prefix}_{seed}.joblib")
    return pd.concat(output, ignore_index=True)


def metrics(frame):
    selected = frame.chosen.to_numpy()
    y = frame.label.to_numpy()
    mask = selected.astype(float)
    air = np.mean(mask * frame.delta_air)
    nh = np.mean(mask * frame.delta_nh_minutes)
    do = np.mean(mask * frame.delta_do_minutes)
    return dict(n=len(frame), positives=int(y.sum()), selections=int(selected.sum()),
                hits=int((y & selected).sum()), prevalence=y.mean(), coverage=selected.mean(),
                precision=y[selected].mean() if selected.any() else np.nan,
                recall=selected[y].mean() if y.any() else np.nan,
                ap=average_precision_score(y, frame.score) if y.any() else np.nan,
                air=air, nh=nh, do=do, pass_policy=air <= -1 and nh <= 0 and do <= 0,
                pass_material=air <= -.005 * frame.base_air.mean() and nh <= 0 and do <= 0)


def run(source, features, dest):
    all_cells = [fit_cell(source, features, p, s) for p in (108,148) for s in range(10,15)]
    decisions = pd.concat(all_cells, ignore_index=True)
    decisions.to_csv(features / "decisions.csv", index=False)
    ids = ["prefix","seed","model","policy"]
    rows = [dict(zip(ids, key), **metrics(frame)) for key, frame in decisions.groupby(ids)]
    scores = pd.DataFrame(rows).sort_values(ids)
    dest.mkdir(exist_ok=True, parents=True)
    scores.to_csv(dest / "scores.csv", index=False)
    aps = scores.pivot(index=ids[:3], columns="policy", values="ap")
    advantage = (aps.z >= aps.obs + .02) & (aps.z >= aps.random_z + .02)
    passed = scores.groupby(["seed","policy"]).pass_policy.all().unstack()
    passed["representation"] = passed.z & advantage.groupby("seed").all()
    passed.to_csv(dest / "decisions.csv")
    print(passed.to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source","features","dest"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    run(args.source, args.features, args.dest)
