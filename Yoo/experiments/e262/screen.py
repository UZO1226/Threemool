"""Fix two change limits from historical air and count their support before evaluation."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process/train_val_test_online_dataset.csv")


def limits(flow):
    delta = flow.groupby(flow.index.normalize()).diff().dropna().to_numpy()
    up = delta[delta > 0]
    down = -delta[delta < 0]
    return dict(up=float(np.quantile(up, .9)), down=float(np.quantile(down, .9)), increases=len(up), decreases=len(down))


def screen(root, out):
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_pickle(root / "e139/main/prefix108/prepared/data.pkl")
    days = data["days"]["train"]
    recorded = pd.read_csv(RAW, sep="\t", parse_dates=["DATETIME"]).set_index("DATETIME")
    air = recorded[[f"Q_air_{k}" for k in range(1, 6)]].sum(axis=1, skipna=False)
    train = air.loc[days[0]:days[-1]]
    assert len(days) == 108 and len(train) == 108 * 96 and train.notna().all()
    bound = limits(train)
    np.testing.assert_allclose(train, data["data"].loc[train.index, "air"], atol=1e-8)
    pd.DataFrame([bound]).to_csv(out / "limits.csv", index=False)
    first = air.groupby(air.index.strftime("%Y-%m-%d")).first()
    rows = []
    for seed in range(10, 15):
        for world in ("raw", "refit"):
            path = root / "e201" / world / f"p108_s{seed}" / "shield_actor_1000.npz"
            with np.load(path) as z:
                day = z["day"]
                take = np.isin(day, data["days"]["val"][:20])
                prev = np.column_stack([first.loc[day].to_numpy(), z["air"][:, :-1]])
                delta = (z["proposed_air"] - prev)[take]
            high = delta > bound["up"] + 1
            low = delta < -bound["down"] - 1
            active = high | low
            active_days = np.unique(day[take][active.any(axis=1)]).size
            assert active.size == 9500
            rows.append(dict(seed=seed, model=world, n=active.size, high=high.sum(), low=low.sum(),
                             active=active.sum(), active_days=active_days, rate=active.mean(),
                             passed=active.mean() >= .05 and active_days >= 10))
    support = pd.DataFrame(rows)
    support.to_csv(out / "support.csv", index=False)
    print(bound)
    print(support.to_string(index=False))
    print("Common passing seeds:", support.groupby("seed").passed.all().sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    screen(a.root, a.out)
