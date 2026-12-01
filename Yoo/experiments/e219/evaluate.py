"""Score floor-constrained trajectories in their actual paired episodes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BINS = [2., 3., 3.5, 4., 5.]
ARMS = ("full", "frozen", "ppo")


def daily(file, dates, table, first):
    with np.load(file) as z:
        np.testing.assert_array_equal(z["day"], np.repeat(dates, 5))
        np.testing.assert_array_equal(z["member"], np.tile(range(5), len(dates)))
        np.testing.assert_allclose(z["quantiles"], table, rtol=0, atol=1e-8)
        before, requested, air, nh4, do = [z[k] for k in ("before", "requested", "air", "nh4", "max_do")]
        for a in (before, requested, air, nh4, do):
            assert a.shape == (len(dates)*5, 95) and np.isfinite(a).all()
        np.testing.assert_array_equal(before[:, 0], first)
        np.testing.assert_array_equal(before[:, 1:], nh4[:, :-1].astype(np.float32))
        floor = table[np.searchsorted(BINS, before, side="left"), 0]
        np.testing.assert_allclose(air, np.maximum(floor, requested), rtol=0, atol=1e-8)
        return pd.DataFrame(dict(day=z["day"], air=air.sum(1)/4,
                                 nh=15*(nh4>4).sum(1), do=15*(do>2).sum(1),
                                 above=100*(air>floor+1e-7).mean(1),
                                 excess=(air-floor).sum(1)/4)).groupby("day").mean()


def compare(left, right):
    delta = left[["air","nh","do"]] - right[["air","nh","do"]]
    return dict(d_air=delta.air, d_nh=delta.nh, d_do=delta["do"],
                passed=bool(delta.air <= 1e-6 and delta.nh < -1e-7 and delta["do"] <= 1e-7))


def run(root):
    out = root / "e219"
    data = pd.read_pickle(root / "e139/main/prefix108/prepared/data.pkl")
    train = pd.concat([data["data"].loc[d] for d in data["days"]["train"]])
    band = np.searchsorted(BINS, train.nh4, side="left")
    table = np.stack([np.percentile(train.air[band==i], [5,50]) for i in range(6)])
    windows = {"early": pd.read_csv(HERE.parent/"e211/dates.csv").query("prefix==108"),
               "fit": pd.read_csv(HERE.parent/"e214/dates.csv").query("replay_free")}
    training = pd.read_pickle(root/"e139/main/prefix148/prepared/data.pkl")["days"]
    policy_dates = set(training["train"]) | set(training["val"])
    assert len(policy_dates) == 188
    summaries, daily_rows = [], []
    for split, frame in windows.items():
        dates = frame.day.tolist()
        assert set(dates) <= policy_dates
        subsets = {len(dates): dates, int(frame.replay_free.sum()): frame.loc[frame.replay_free,"day"].tolist()}
        first = np.repeat([data["data"].loc[d].nh4.iloc[0] for d in dates], 5).astype(np.float32)
        for model in ("raw","refit"):
            lookup = ("q05_rule","q05_shield","median_shield") if split == "early" else ("q05_rule",)
            for seed in [-1,*range(8)]:
                folder = out/split/model/("lookup" if seed == -1 else f"s{seed}")
                for arm in lookup if seed == -1 else ARMS:
                    t = daily(folder/f"{arm}.npz", dates, table, first)
                    daily_rows.append(t.reset_index().assign(model=model, seed=seed, arm=arm, split=split))
                    for n, ds in subsets.items():
                        summaries.append(dict(days=n, model=model, seed=seed, arm=arm, **t.loc[ds].mean().to_dict()))
    summary = pd.DataFrame(summaries)
    pairs = []
    for (n, model), chunk in summary.groupby(["days","model"]):
        indexed = chunk.set_index(["arm","seed"])
        for s in range(8):
            for left, right in (("full","frozen"),("full","ppo"),("frozen","full"),("ppo","full"),
                                *((a, "q05_rule") for a in ARMS)):
                ref = indexed.loc[(right, -1 if right=="q05_rule" else s)]
                pairs.append(dict(days=n, model=model, seed=s, left=left, right=right,
                                  **compare(indexed.loc[(left,s)], ref)))
    pairs = pd.DataFrame(pairs)
    both = pairs.groupby(["days","seed","left","right"]).passed.all().rename("passed").reset_index()
    joint = both.query("left=='full' and right in ['ppo','frozen']").groupby(["days","seed"]).passed.all()
    e218 = pd.read_csv(HERE.parent/"e218/results.csv")
    ladder = pd.concat([e218.query("split=='early' and arm in ['actor','rule','q05','shield','median']"),
                        summary.query("days in [34,40] and seed==-1")], ignore_index=True)
    ladder = ladder.groupby(["days","model","arm"])[["air","nh","do"]].mean().reset_index()
    for name, frame in (("daily",pd.concat(daily_rows)),("results",summary),("pairs",pairs),
                        ("both_models",both),("joint",joint.reset_index()),("ladder",ladder)):
        frame.to_csv(out/f"{name}.csv",index=False)
    print(joint.groupby("days").sum().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
