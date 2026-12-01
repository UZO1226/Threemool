"""Display mean savings per date and changes under the schedule decomposition."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("cells", type=Path)
p.add_argument("output", type=Path)
a = p.parse_args()
data = pd.read_csv(a.cells)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained", gridspec_kw={"width_ratios":[1.6,1]})
for w, label, color, offset in (("raw", "Original", "#23668b", -.13), ("refit", "Refit", "#c05921", .13)):
    f = data[(data.world == w) & data.found].copy()
    by_day = f[f.arm == "chosen"].groupby("day").saving.agg(["mean", "size"])
    by_day.loc[by_day["size"] != 5, "mean"] = float("nan")
    axes[0].plot(pd.to_datetime(by_day.index), by_day["mean"], ".-", color=color, label=label, lw=1)
    f["change"] = f.nh - f.nh0
    averages = f.groupby("arm").change.mean()
    axes[1].bar([x+offset for x in range(3)], averages.loc[["chosen", "down", "up"]], width=.25,color=color)
axes[0].axhline(5, lw=1, color="0.5", ls="--")
axes[0].set_ylabel("Air saved relative to replay (%)")
axes[0].set_xlabel("Development date")
axes[0].tick_params(axis="x", rotation=30)
axes[0].legend(frameon=False)
axes[1].axhline(.05, lw=1, color="0.5", ls="--")
axes[1].axhline(0, lw=.6, color="0.35")
axes[1].set_xticks(range(3), ["Full", "Cuts only", "Increases only"])
axes[1].set_ylabel("Change in mean NH4 (mg N/L)")
fig.savefig(a.output, dpi=180)
