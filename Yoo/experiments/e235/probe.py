"""Evaluate decision-time prediction with identical date partitions for every policy."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/jio/fcsrl_src/results/e235")
SPLITS = ("train_raw", "dev_raw", "dev_refit")
FEATURES = [f"obs{i}" for i in range(13)] + ["stage"]
PARAMS = dict(max_iter=100, learning_rate=.07, max_leaf_nodes=15, min_samples_leaf=30,
              l2_regularization=1., early_stopping=False, random_state=71)


def calendar(days, split):
    """Construct nonoverlapping response windows inside each evaluation fold."""
    blocks = np.array_split(np.unique(days), 6 if split == "train_raw" else 1)
    fold, triples = {}, []
    for i, block in enumerate(blocks):
        fold.update(dict.fromkeys(block, i))
        j = 0
        while j+2 < len(block):
            first, _, last = block[j:j+3]
            if np.datetime64(last)-np.datetime64(first) == np.timedelta64(2, "D"):
                triples.append(tuple(block[j:j+3]))
                j += 3
            else:
                j += 1
    return fold, triples


def tables(split):
    pieces = []
    triples = []
    for arm in ("ppo", "frozen", "full"):
        for seed in range(8, 16):
            with np.load(ROOT / arm / f"seed{seed}" / f"{split}.npz") as z:
                days, members = z["day"], z["member"]
                folds, groups = calendar(days, split)
                n = len(days)
                obs = z["obs"]
                assert obs.shape == (n, 7, 13)
                df = pd.DataFrame(obs.reshape(-1, 13), columns=FEATURES[:-1])
                df["stage"] = np.tile(np.arange(7), n)
                df["action"] = z["act"].ravel()
                df["day"] = np.repeat(days, 7)
                df["member"] = np.repeat(members, 7)
                df["fold"] = df.day.map(folds)
                df["arm"], df["seed"] = arm, seed
                df["daily"] = np.repeat(z["day_gap"], 7)
                df["local"] = (z["actual"]-z["neutral"]).mean(2).ravel()
                df["eligible"] = z["start"].ravel() <= 4
                df["event"] = (z["actual"].max(2).ravel() > 4).astype(int)
                df["neutral_event"] = z["neutral"].max(2).ravel() > 4
                first = df.loc[df.stage == 0].set_index(["day", "member"])
                if groups:
                    triple = first.loc[([g[0] for g in groups], slice(None)), :].copy()
                    last_days = {g[0]: g for g in groups}
                    triple["triple"] = [first.loc[([(day, member) for day in last_days[start]]),
                                                   "daily"].mean() for start, member in triple.index]
                    triples.append(triple.reset_index())
                pieces.append(df)
    rows = pd.concat(pieces, ignore_index=True)
    return {"daily": rows.loc[rows.stage == 0], "local": rows,
            "triple": pd.concat(triples, ignore_index=True) if triples else rows.iloc[:0].assign(triple=[]),
            "event": rows.loc[rows.eligible]}


def predict(train, test, target, with_action):
    cols = FEATURES + (["action"] if with_action else [])
    baseline = test.stage.map(train.groupby("stage")[target].mean()).fillna(train[target].mean())
    if train[target].nunique() == 1:
        prediction = np.full(len(test), train[target].iloc[0])
    elif target == "event":
        model = HistGradientBoostingClassifier(**PARAMS).fit(train[cols], train[target])
        prediction = model.predict_proba(test[cols])[:, 1]
    else:
        model = HistGradientBoostingRegressor(**PARAMS).fit(train[cols], train[target])
        prediction = model.predict(test[cols])
    return np.array(baseline), prediction


def evaluate(data, target):
    train = data["train_raw"][target]
    summary, predictions = [], []
    for split in SPLITS:
        rows = data[split][target].copy().reset_index(drop=True)
        if train.empty or rows.empty:
            summary.append(dict(target=target, split=split, rows=len(rows), supported=False))
            continue
        rows["base"] = rows["state"] = rows["command"] = np.nan
        for fold in sorted(rows.fold.unique()) if split == "train_raw" else [None]:
            fit = train.loc[train.fold != fold] if fold is not None else train
            test = rows.loc[rows.fold == fold] if fold is not None else rows
            assert set(fit.day).isdisjoint(test.day)
            for mode in ("state", "command"):
                baseline, predicted = predict(fit, test, target, mode == "command")
                rows.loc[test.index, "base"] = baseline
                rows.loc[test.index, mode] = predicted
        y = rows[target]
        assert np.isfinite(rows[["state", "command", "base", target]]).all().all()
        denom = ((y-rows.base)**2).sum()
        scores = {mode: 1-((y-rows[mode])**2).sum()/denom if denom > 0 else np.nan
                  for mode in ("state", "command")}
        support = True
        extra = {}
        if target == "event":
            pos, neg = (rows.loc[y == sign, "day"].nunique() for sign in (1, 0))
            support = min(pos, neg) >= 5
            extra = dict(positive_days=pos, negative_days=neg, prevalence=y.mean(),
                         branch_discordance=(y != rows.neutral_event).mean())
        summary.append(dict(target=target, split=split, rows=len(rows), days=rows.day.nunique(),
                            supported=support and denom > 0, **scores, gain=scores["command"]-scores["state"], **extra))
        predictions.append(rows[["day", "member", "seed", "arm", "stage", "fold", target,
                                 "base", "state", "command"]].rename(columns={target: "y"}).assign(split=split))
    if predictions:
        pd.concat(predictions).to_csv(ROOT / f"{target}_predictions.csv.gz", index=False)
    return summary


if __name__ == "__main__":
    data = {split: tables(split) for split in SPLITS}
    results = []
    for target in ("daily", "local", "triple", "event"):
        results.extend(evaluate(data, target))
        print(target, results[-3:], flush=True)
    pd.DataFrame(results).to_csv(HERE / "scores.csv", index=False)
