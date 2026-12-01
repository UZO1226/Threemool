"""Draw within-date differences from the paired daily output of summary.py."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


def plot(table, seed, stage, path):
    table = table[(table.seed == seed) & (table.stage == stage)]
    dates = pd.date_range("2021-09-11" if stage == "early" else "2021-10-21", periods=20)
    metrics = [("air", "공급 공기 변화\n(천 m³/일)", 1_000),
               ("nh", "NH₄ 초과 시간 변화\n(분/일)", 1),
               ("do", "최대 DO 초과 시간 변화\n(분/일)", 1),
               ("mean_nh4", "평균 NH₄ 변화\n(mg/L)", 1)]
    methods = [("cumulative", "누적 수질", "#155b87", "o", -.15),
               ("last", "직전 15분 수질", "#b04a23", "D", .15)]
    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10})
    fig, axes = plt.subplots(4, 2, figsize=(10.3, 7.7), sharex=True, sharey="row")
    fig.subplots_adjust(left=.16, right=.975, bottom=.11, top=.81, wspace=.12, hspace=.31)
    handles = []
    pos = np.arange(len(dates))
    for j, (world, title) in enumerate((("raw", "원본 공정"), ("refit", "재적합 공정"))):
        axes[0, j].set_title(title, fontsize=12, weight="bold")
        for i, (key, label, scale) in enumerate(metrics):
            ax = axes[i, j]
            ax.axhline(0, color="#515b64", lw=.8, zorder=1)
            ax.grid(axis="y", linewidth=.5, color="#dfe4e7")
            ax.set_axisbelow(True)
            for method, name, color, marker, shift in methods:
                values = table[(table.world == world) & (table.method == method)].sort_values("day")
                np.testing.assert_array_equal(pd.to_datetime(values.day).to_numpy(), dates.to_numpy())
                ys = values[key].to_numpy() / scale
                ax.vlines(pos + shift, 0, ys, color=color, lw=.8, alpha=.45)
                handle = ax.scatter(pos + shift, ys, s=21, marker=marker, color=color,
                                    edgecolor="white", linewidth=.4, zorder=2, label=name)
                if i == j == 0:
                    handles.append(handle)
            if j == 0:
                ax.set_ylabel(label)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#b1b9be")
            ax.tick_params(length=0, pad=4)
    ticks = [0, 4, 9, 14, 19]
    for ax in axes[-1]:
        ax.set_xticks(ticks, dates[ticks].strftime("%m/%d"))
        ax.set_xlim(-.65, len(dates)-.35)
    fig.text(.06, .95, f"정책 시드 {seed}의 날짜별 폭기량과 수질 변화", fontsize=16, weight="bold")
    fig.text(.06, .895, "같은 날짜와 공정 구성원에서 원 정책을 짝지어 뺀 값 · 점 하나는 구성원 5개의 평균")
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.98, .982), ncol=2,
               frameon=False, columnspacing=.8, handletextpad=.2)
    fig.text(.06, .035, "음수는 원 정책보다 감소했음을 뜻합니다. NH₄ 초과는 4 mg/L, 최대 DO 초과는 2 mg/L를 기준으로 합니다.", fontsize=9)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("daily", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--stage", choices=("early", "late"), required=True)
    args = parser.parse_args()
    plot(pd.read_csv(args.daily), args.seed, args.stage, args.image)
