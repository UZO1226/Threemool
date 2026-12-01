"""Plot the actual water and air changes for the two novel interior policies."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def plot(source, output):
    tables = pd.concat([pd.read_csv(source / f"seed{s}_day_check.csv") for s in (10, 13)])
    order = [(10, "fit", 1.), (10, "check", 1.), (10, "check", .5), (10, "check", .25),
             (13, "fit", 1.)]
    values = {w: [] for w in ("raw", "refit")}
    for seed, stage, size in order:
        selected = tables.query("seed == @seed and phase == @stage and scale == @size")
        assert len(selected) == 24
        for world in values:
            rows = selected[selected.world == world]
            assert rows.day.nunique() == len(rows) == 12
            values[world].append([-100 * rows.air.sum() / rows.base_air.sum(),
                                  rows.nh.mean(), rows["do"].mean(), rows.mean_nh4_change.mean()])
    panels = [
        ("공급 공기 절감률 (%)", (-1.4, 1.6), [-1, 0, 1]),
        ("NH₄ 초과 변화 (분/일)", (-24, 6), [-20, -10, 0]),
        ("최대 DO 초과 변화 (분/일)", (-5, 2), [-4, -2, 0]),
        ("평균 NH₄ 변화 (mg N/L)", (-.055, .065), [-.04, 0, .05]),
    ]
    raw_color, refit_color = "#15528a", "#a7471e"
    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10})
    fig, axes = plt.subplots(1, 4, figsize=(11.6, 3.9), sharey=True)
    fig.subplots_adjust(left=.185, right=.982, bottom=.20, top=.72, wspace=.24)
    pos = np.arange(len(order))
    for j, (ax, (title, limits, ticks)) in enumerate(zip(axes, panels)):
        boundary = .05 if j == 3 else 0
        ax.axvspan(boundary if j == 0 else limits[0], limits[1] if j == 0 else boundary,
                   color="#e9f3eb", zorder=0)
        ax.axvline(boundary, color="#57946b", linewidth=.9)
        ax.axhline(3.5, color="#9ca2a8", linewidth=.8)
        for y in pos:
            ax.hlines(y, *limits, color="#dcdfe1", linewidth=.6, zorder=1)
        for world, color, marker, offset in (("raw",raw_color,"o",-.12), ("refit",refit_color,"D",.12)):
            ax.scatter(np.array(values[world])[:, j], pos+offset, color=color, edgecolors="white",
                       linewidths=.6, marker=marker, s=53, zorder=3)
        ax.set(xlim=limits, xticks=ticks, ylim=(4.5, -.5), title=title)
        ax.tick_params(axis="both", length=0, pad=5)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#a7adb1")
    axes[0].set_yticks(pos, ["시드 10   적합 · 전체", "확인 · 전체", "확인 · ½", "확인 · ¼", "시드 13   적합 · 전체"])
    fig.text(.025, .94, "중간 정책에서 실제로 달라진 공급 공기와 수질", fontsize=15, weight="bold")
    fig.text(.025, .842, "각 행은 12일과 공정 구성원 5개의 평균입니다. 음영은 해당 지표의 과거 채택 범위입니다.", fontsize=10)
    handles = [Line2D([], [], marker=marker, color=color, linestyle="", label=label)
               for marker, color, label in (("o",raw_color,"원본 공정"), ("D",refit_color,"재적합 공정"))]
    fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(.986, .004),
               ncol=2, frameon=False, handletextpad=.2, columnspacing=1.)
    fig.text(.025, .060, "공기는 0% 초과 절감, 두 초과 시간은 증가 0분 이하, 평균 NH₄ 증가는 +0.05 mg N/L 이하가 필요합니다.", fontsize=9)
    fig.savefig(output, dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(Path(__file__).resolve().parent, args.output)
