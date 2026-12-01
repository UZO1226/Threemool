"""Show the four registered criteria for every cumulative-feedback policy seed."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


def draw(metrics, development, output):
    stages = (("early", "9월 11~30일"), ("late", "10월 21일~11월 9일")) if development else (
        ("fit", "과거 적합 12일"), ("check", "별도 확인 12일"))
    worlds = (("raw", "원본 공정"), ("refit", "재적합 공정"))
    labels = ["공기 절감\n(%)", "NH₄ 초과\n(분/일)", "DO 초과\n(분/일)", "평균 NH₄\n(mg/L)"]
    keys = ["saving_pct", "nh", "do", "mean_nh4"]
    data = metrics[metrics.method.eq("cumulative")].set_index(["stage", "world", "seed"]).sort_index()
    seeds = list(range(10, 15))
    palette = ["#f5d2b8", "#d8e9ed"]
    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4))
    fig.subplots_adjust(left=.10, right=.975, bottom=.16, top=.78, wspace=.22, hspace=.46)
    for i, (stage, name) in enumerate(stages):
        for j, (world, plant) in enumerate(worlds):
            rows = data.loc[(stage, world), :]
            np.testing.assert_array_equal(rows.index, seeds)
            values = rows[keys].to_numpy()
            assert np.isfinite(values).all()
            air, nh, oxygen, mean = values.T
            passed = np.column_stack([air >= .5 if development else air > 0, nh <= 0, oxygen <= 0, mean <= .05])
            np.testing.assert_array_equal(passed.all(axis=1), rows.strong)
            ax = axes[i, j]
            ax.imshow(passed.astype(int), aspect="auto", cmap=ListedColormap(palette), vmin=0, vmax=1)
            for y, line in enumerate(values):
                for x, value in enumerate(line):
                    ax.text(x, y, f"{value:+.4f}" if x == 3 else f"{value:+.2f}",
                            ha="center", va="center", fontsize=10, color="#1d2a35")
            ax.set_title(f"{name}   /   {plant}", loc="left", fontsize=12, weight="bold", pad=9)
            ax.set_xticks(range(4), labels)
            ax.set_yticks(range(5), [f"시드 {s}" for s in seeds])
            ax.set_xticks(np.arange(-.5, 4), minor=True)
            ax.set_yticks(np.arange(-.5, 5), minor=True)
            ax.grid(which="minor", color="white", linewidth=1.8)
            ax.tick_params(which="both", length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.text(.045, .937, "누적 수질 제어의 시드별 공기 절감과 수질 변화", fontsize=18, weight="bold")
    fig.text(.045, .879, "같은 날짜, 정책 시드, 공정 구성원에서 감량 없는 FCSRL + Park와 짝지어 계산")
    fig.legend(handles=[Patch(facecolor=palette[1], label="기준 충족"),
                        Patch(facecolor=palette[0], label="기준 미달")],
               loc="upper right", bbox_to_anchor=(.978, .964), frameon=False, ncol=2,
               handlelength=1.2, columnspacing=1)
    air_rule = "공기 절감 ≥ 0.5%" if development else "공기 절감 > 0%"
    fig.text(.045, .053, f"{air_rule}     NH₄와 최대 DO 초과 시간 변화 각각 ≤ 0분/일     평균 NH₄ 변화 ≤ +0.05 mg/L")
    fig.text(.045, .018, "각 행의 네 기준을 모두 충족해야 해당 조건을 통과한다. 색은 반올림 전 수치로 판정했다.", fontsize=9)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("period", choices=("historical", "development"))
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    draw(pd.read_csv(args.metrics), args.period == "development", args.image)
