"""Compare executable and hindsight schedules at the worse of the two plant savings."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


PERIODS = (("check", "별도 확인 12일", 0.), ("september", "9월 20일", .5),
           ("october_november", "10~11월 20일", .5))
METHODS = (("morning", "아침에 선택", "o", "#176D87"),
           ("common", "사후 공통 일정", "s", "#B15426"),
           ("split", "사후 공정별 일정", "^", "#4F6458"))


def plot(source, output):
    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 4.25), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.975, top=.77, bottom=.29, wspace=.11)
    for ax, (prefix, title, threshold) in zip(axes, PERIODS):
        table = pd.read_csv(source / f"{prefix}_opportunities.csv").set_index(["seed", "world"]).sort_index()
        expected = pd.MultiIndex.from_product([range(10, 15), ["raw", "refit"]], names=table.index.names)
        pd.testing.assert_index_equal(table.index, expected)
        assert (table.days == (12 if prefix == "check" else 20)).all()
        ax.axvline(0, color="#BBC0C4", linewidth=.9)
        if threshold:
            ax.axvline(threshold, color="#737779", linewidth=1, linestyle=":")
        for seed in range(10, 15):
            pair = table.loc[seed]
            values = [pair[f"{field}_pct"].min() for field, *_ in METHODS]
            ax.plot([min(values), max(values)], [seed, seed], color="#D5D9DB", linewidth=1.3, zorder=0)
            for x, (field, _, marker, color) in zip(values, METHODS):
                water = pair[f"{field}_water_pass"].all()
                ax.scatter(x, seed, marker=marker, s=47, facecolor=color if water else "white",
                           edgecolor=color, linewidth=1.5, zorder=2)
        ax.set_title(title, fontsize=12)
        ax.set_yticks(range(10, 15))
        ax.tick_params(axis="both", length=0, labelsize=9)
        ax.margins(x=.08, y=.12)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("정책 시드")
    fig.text(.085, .92, "일정을 고르는 시점에 따른 공급 공기 절감률", fontsize=16, weight="bold")
    fig.text(.085, .84, "각 점은 원본과 재적합 모의 공정 중 절감률이 작은 쪽을 표시한다.", fontsize=10)
    fig.text(.53, .18, "기준 운전 대비 공급 공기 절감률 (%)", ha="center", fontsize=10)
    legend = [Line2D([], [], marker=m, linestyle="", markersize=7, color=c, label=label)
              for _, label, m, c in METHODS]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.52, .075), ncol=3, frameon=False, fontsize=10)
    fig.text(.085, .041, "빈 점은 두 공정 중 적어도 하나가 수질 기준에 미달한 경우다. 개발 기간의 점선은 0.5% 절감 기준이다.", fontsize=9)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    plot(args.source, args.output)
