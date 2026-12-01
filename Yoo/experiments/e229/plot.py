"""Plot held-member outcomes for the three learned policies."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


def plot():
    folder = Path(__file__).resolve().parent
    rows = pd.read_csv(folder / "summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, constrained_layout=True)
    colors = {"ppo": "#356994", "frozen": "#ab6731", "full": "#31775a"}
    for ax, world, title in zip(axes, ["raw", "refit"], ["Original surrogate", "Refitted surrogate"]):
        data = rows[rows.world == world]
        for arm, color in colors.items():
            sub = data[data.arm == arm]
            ax.scatter(sub.saving, sub.nh, edgecolors=color,
                       facecolors=[color if valid else "none" for valid in sub.water], s=48)
        ax.axhline(.05, color="0.4", linestyle=":", lw=1)
        ax.axvline(5, color="0.4", linestyle=":", lw=1)
        planner = data[data.arm == "planner"].iloc[0]
        ax.scatter(planner.saving, planner.nh, marker="x", color="black", s=60)
        ax.set_title(title)
        ax.set_xlabel("Daily air saved vs logged replay (%)")
    axes[0].set_ylabel("Mean NH4 change vs logged replay (mg N/L)")
    handles = [Line2D([], [], color=c, marker="o", linestyle="none", label=a)
               for a, c in colors.items()]
    handles.append(Line2D([], [], color="black", marker="x", linestyle="none", label="planner"))
    fig.legend(handles=handles, loc="outside lower center", ncols=4)
    fig.savefig(folder / "held.png", dpi=160)


if __name__ == "__main__":
    plot()
