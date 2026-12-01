"""Rebuild learning curves from the original 24 run logs."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

out = Path(__file__).resolve().parent
logs = Path("/home/jio/fcsrl_src/results/e229")
frames = []
for arm in ("ppo","frozen","full"):
    for seed in range(8):
        path = logs/arm/f"seed{seed}"/"training.json"
        frames.append(pd.DataFrame(json.loads(path.read_text())).assign(arm=arm,seed=seed))
cols = ["cost","lag","sampled_saving_m3"]
avg = pd.concat(frames).groupby(["arm","update"])[cols].mean()
avg.to_csv(out/"training_curves.csv")
fig, axes = plt.subplots(3,1,sharex=True,figsize=(6.6,6),layout="constrained")
for arm, group in avg.groupby(level=0):
    for ax, col in zip(axes, cols):
        ax.plot(group.index.get_level_values("update"),group[col],label=arm)
axes[0].axhline(.1,ls=":",color="black")
for ax, label in zip(axes,["Daily violation fraction","Multiplier","Daily air saved (m³)"]):
    ax.set_ylabel(label)
axes[0].legend(ncols=3)
axes[-1].set_xlabel("PPO update")
fig.savefig(out/"training_curves.png",dpi=160)
