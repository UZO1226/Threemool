"""Fit state-only response probes and evaluate on separate dates and visitor policies."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from branches import HERE, OUT
sys.path.insert(0, str(HERE.parent / "e235"))
from probe import PARAMS, FEATURES


def load_rows(path):
    with np.load(path) as z:
        branches = z["branches"]
        x = pd.DataFrame(z["obs"].reshape(-1,13),columns=FEATURES[:-1])
        x["stage"] = np.tile(np.arange(7),len(z["day"]))
        x["member"] = np.repeat(z["member"],7)
        x["day"] = np.repeat(z["day"],7)
        x["response"] = (branches[:,:,1,:,1]-branches[:,:,0,:,1]).mean(-1).ravel()
        x["saving"] = 100*(1-branches[:,:,1,:,0].sum(-1)/branches[:,:,0,:,0].sum(-1)).ravel()
    return x


def fit_models(train, seed):
    rng = np.random.default_rng(seed)
    shuffled = train.response.copy()
    for _, group in train.groupby(["stage","member"]):
        order = rng.permutation(group.index)
        shuffled.loc[order] = train.loc[np.roll(order,1),"response"].to_numpy()
    models = {}
    for kind, cols, y in [("all",FEATURES,train.response),("nh",["obs0","stage"],train.response),
                          ("shuffled",FEATURES,shuffled)]:
        models[kind] = (HistGradientBoostingRegressor(**PARAMS).fit(train[cols], y), cols)
    return train.groupby("stage").response.mean(), models


def predict(frame, fitted):
    stage_mean, models = fitted
    result = frame[["day","member","stage","response","saving","obs0"]].copy()
    result["baseline"] = frame.stage.map(stage_mean)
    for name,(model,cols) in models.items():
        result[name] = model.predict(frame[cols])
    return result


def summarize(group):
    denom = ((group.response-group.baseline)**2).sum()
    row = {key:1-((group.response-group[key])**2).sum()/denom for key in ("all","nh","shuffled")}
    row["gain"] = row["all"] - row["nh"]
    row["rho_model"] = spearmanr(group.response,group["all"]).statistic
    row["rho_nh"] = spearmanr(group.response,group.obs0).statistic
    row["days"], row["rows"] = group.day.nunique(),len(group)
    return row


def main():
    train = load_rows(OUT/"raw_train_neutral.npz").query("member<4")
    cv = []
    for i, days in enumerate(np.array_split(np.unique(train.day),6)):
        test = train.day.isin(days)
        cv.append(predict(train[test],fit_models(train[~test],7700+i)))
    groups = {"cv":pd.concat(cv).sort_index()}
    fitted = fit_models(train,7777)
    for world in ("raw","refit"):
        for arm in ("neutral","full"):
            data = load_rows(OUT/f"{world}_dev_{arm}.npz")
            assert set(train.day).isdisjoint(data.day)
            groups[f"{world}_{arm}"] = predict(data if arm=="neutral" else data[data.stage>0], fitted)
    pd.concat(groups,names=["sample","row"]).to_csv(OUT/"predictions.csv.gz",compression="gzip")
    scores = pd.DataFrame({k:summarize(v) for k,v in groups.items()}).T
    scores.to_csv(HERE/"scores.csv",index_label="sample")
    bins = pd.concat(groups,names=["sample","row"]).reset_index()
    bins["band"] = pd.cut(bins.obs0,[-np.inf,.3,.5,2.,4.,np.inf])
    bins.groupby(["sample","band"],observed=True).agg(n=("response","size"),nh_change=("response","mean"),
                                      air_saving=("saving","mean")).to_csv(HERE/"bands.csv")
    print(scores.round(4).to_string())


if __name__ == "__main__":
    main()
