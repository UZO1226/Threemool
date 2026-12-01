"""Plot matched training budgets on their physical air and quality scales."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

here = Path(__file__).resolve().parent
if __name__ == "__main__":
    df = pd.read_csv(here / "stage1.csv")
    grid = pd.read_csv(here / "references.csv").query("days == 108")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, column, label, limit in zip(
        axes, ["nh", "nh_min", "do_min"], ["Mean NH4 (mg N/L)", "NH4 above 4 (min/day)",
                                             "Max DO above 2 (min/day)"], [.05, 1860/432, 720/432]
    ):
        for _, pair in df.groupby("seed"):
            ax.plot(pair.save, pair[column], color=".75", zorder=0)
        for scale, points in df.groupby("scale"):
            ax.scatter(points.save, points[column], label=f"Cost x{scale}")
        for row in grid.itertuples():
            pair = row.policy == "pair"
            ax.scatter(row.save, getattr(row, column), c="black" if pair else ".6",
                       marker="*" if pair else "x", s=70 if pair else 25,
                       label="Planner" if pair else ("Fixed" if row.policy == "fixed0.98" else None))
        ax.axhline(limit, linestyle=":", color=".4")
        ax.axvline(1, linestyle=":", color=".4")
        ax.set_ylabel("Change in " + label)
        ax.set_xlabel("Air saved vs neutral (%)")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(here / "tradeoff.png", dpi=150)
