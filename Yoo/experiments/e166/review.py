"""Independent follow-up on the secondary spread arm requested in round three."""
import pandas as pd
import numpy as np
from online import OUT

rows = []
for (prefix, endpoint), group in pd.read_csv(OUT / "predictions.csv",parse_dates=["time"]).groupby(["prefix","forecast"]):
    diff = (group.target - group.online_spread).abs() - group.target.abs()
    by_day = diff.groupby(group.time.dt.date).agg(["sum","size"])
    draws = np.random.default_rng(0).integers(40,size=(2000,8,1))
    days = ((draws + np.arange(5)) % 40).reshape(-1,40)
    intervals = np.quantile(by_day["sum"].to_numpy()[days].sum(axis=1) / by_day["size"].to_numpy()[days].sum(axis=1), [.025,.975])
    rows.append([prefix, endpoint, diff.mean(), *intervals])
pd.DataFrame(rows, columns=["prefix","forecast","spread_minus_zero","low","high"]).to_csv(OUT/"review.csv",index=False)
