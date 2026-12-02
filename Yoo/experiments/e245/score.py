"""Cross held-out dynamics members with disjoint calendar folds."""
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from shared import HERE, OUT

sys.path.insert(0, str(HERE.parent / "e235"))
from probe import PARAMS


def load(world, split):
    with np.load(OUT / f"{world}_{split}.npz") as z:
        data = {k: z[k] for k in z}
    metrics = data["metrics"]  # state, arm, member, horizon, metric
    data["target"] = (metrics[:, 1:, :, 1, 1].mean(1) - metrics[:, 0, :, 1, 1])
    data["x"] = np.column_stack([data["obs"], data["stage"]])
    return data


def predict(train, test, fit, evaluate, member, seed):
    y = np.delete(train["target"][fit], member, axis=1).mean(1)
    stage = train["stage"][fit]
    rng = np.random.default_rng(seed)
    shuffled = y.copy()
    for s in np.unique(stage):
        pos = np.flatnonzero(stage == s)
        shuffled[pos] = y[rng.permutation(pos)]
    query = test["stage"][evaluate]
    baseline = np.array([y[stage == s].mean() if (stage == s).any() else y.mean() for s in query])
    models = [HistGradientBoostingRegressor(**PARAMS).fit(train["x"][fit], target)
              for target in (y, shuffled)]
    return np.column_stack([baseline, *[m.predict(test["x"][evaluate]) for m in models]])


def main():
    summary, detail, secondary = [], [], []
    for world in ("raw", "refit"):
        train = load(world, "train")
        dev = load(world, "dev")
        blocks = np.array_split(np.unique(train["day"]), 6)
        assert set(train["day"]).isdisjoint(dev["day"])
        for split, data in (("train", train), ("dev", dev)):
            y = data["target"]
            corr = np.corrcoef(y.T)[np.triu_indices(5, 1)].mean()
            agree = (np.maximum((y < 0).sum(1), (y > 0).sum(1)) >= 4).mean()
            n = len(y)
            predictions = np.full((n, 5, 3), np.nan)
            scores = []
            for member in range(5):
                for i, block in enumerate(blocks if split == "train" else [None]):
                    fit = ~np.isin(train["day"], block) if split == "train" else np.ones(len(train["day"]), bool)
                    test = ~fit if split == "train" else np.ones(n, bool)
                    assert set(train["day"][fit]).isdisjoint(data["day"][test])
                    predictions[test, member] = predict(train, data, fit, test, member, 24500+i)
                ranks = [spearmanr(y[:, member], col).statistic for col in predictions[:, member].T]
                scores.append(ranks)
                detail.append(dict(world=world, split=split, member=member, time=ranks[0], model=ranks[1], shuffled=ranks[2]))
            assert np.isfinite(predictions).all()
            np.savez_compressed(OUT / f"scores_{world}_{split}.npz", predictions=predictions, day=data["day"],
                                stage=data["stage"], target=y)
            time, model, shuffled = np.mean(scores, axis=0)
            summary.append(dict(world=world, split=split, days=len(np.unique(data["day"])), states=n,
                                correlation=corr, agreement=agree, share_pass=int(corr>=.30 and agree>=.60),
                                time=time, model=model, shuffled=shuffled,
                                predict_pass=int(model>=.30 and model-time>=.10 and model>shuffled)))
            for j, hours in enumerate((3, 6)):
                for p, phase in enumerate(("forward", "reverse"), 1):
                    delta = data["metrics"][:, p, :, j] - data["metrics"][:, 0, :, j]
                    a, h, nhm, dom = delta.mean(axis=(0, 1))
                    secondary.append(dict(world=world, split=split, hours=hours, phase=phase,
                                          air_m3=a, nh=h, nh_minutes=nhm, do_minutes=dom))
    for name, rows in (("criteria", summary), ("members", detail), ("horizons", secondary)):
        pd.DataFrame(rows).to_csv(HERE / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
