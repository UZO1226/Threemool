"""Plot checked cost and multiplier histories."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent


def plot():
    frame = pd.read_csv("/home/jio/fcsrl_src/results/e232/learning.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    for ax, (arm, label, threshold) in zip(axes, [("binary", "Binary", .15), ("signed", "Signed", .05)]):
        for seed, grp in frame[frame.arm == arm].groupby("seed"):
            ax[0].plot(grp["update"], grp.cost.rolling(10).mean(), label=str(seed))
            ax[1].plot(grp["update"], grp.lag)
        ax[0].axhline(threshold, color="grey", linestyle="--")
        ax[0].set_ylabel(label + (" failure fraction" if arm == "binary" else " NH4 gap (mg N/L)"))
        ax[1].set_ylabel("PID multiplier")
    axes[0, 0].legend(title="Seed", ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel("PPO update")
    fig.tight_layout()
    fig.savefig(HERE / "learning.png", dpi=150)


if __name__ == "__main__":
    plot()
