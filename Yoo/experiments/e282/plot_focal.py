"""Plot the two preregistered sensor-mapping comparisons from checked paired means."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


def plot(table, path):
    labels = [(13,"fit",1.,"raw"), (13,"fit",1.,"refit"),
              (10,"check",.25,"raw"), (10,"check",.25,"refit")]
    keys = ["seed","stage","scale","world"]
    groups = {}
    for mapping in ("legacy","corrected"):
        sub = table[table.mapping == mapping].set_index(keys)
        assert len(sub) == 4 and sub.index.is_unique
        groups[mapping] = sub.loc[labels]
    metrics = [("saving_pct","공급 공기 절감률 (%)",0.),
               ("nh","NH₄ 초과 변화 (분/일)",0.),
               ("do","최대 DO 초과 변화 (분/일)",0.),
               ("mean_nh4","평균 NH₄ 변화 (mg/L)",.05)]
    plt.rcParams.update({"font.family":["Noto Sans CJK JP","DejaVu Sans"], "font.size":10})
    fig, axes = plt.subplots(1,4,figsize=(12.4,4.35),sharey=True)
    fig.subplots_adjust(left=.219,right=.98,top=.73,bottom=.235,wspace=.29)
    pos = np.arange(4)
    colors = ("#205781","#aa492b")
    for ax,(col,title,boundary) in zip(axes,metrics):
        a,b = (g[col].to_numpy() for g in groups.values())
        lo,hi = min(*a,*b,0.,boundary),max(*a,*b,0.,boundary)
        pad = .13*(hi-lo) if hi > lo else 1.
        lo,hi = lo-pad,hi+pad
        ax.axvspan(boundary if col=="saving_pct" else lo, hi if col=="saving_pct" else boundary,
                   color="#edf4ef",zorder=0)
        ax.axvline(boundary,color="#5c8768",linewidth=1.)
        ax.axhline(1.5,color="#b8bfc3",linewidth=.7)
        for y,start,end in zip(pos,a,b):
            ax.plot([start,end],[y-.11,y+.11],color="#707c84",lw=1.25,zorder=2)
        ax.scatter(a,pos-.11,s=48,color=colors[0],marker="o",edgecolors="white",linewidths=.65,zorder=3)
        ax.scatter(b,pos+.11,s=50,color=colors[1],marker="D",edgecolors="white",linewidths=.65,zorder=3)
        ax.set(title=title,xlim=(lo,hi),ylim=(3.55,-.55))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4,steps=[1,2,2.5,5,10]))
        ax.tick_params(axis="both",length=0,pad=5)
        for side in ("top","right","left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#adb4b9")
    axes[0].set_yticks(pos,["시드 13 · 전체 · 적합 · 원본","시드 13 · 전체 · 적합 · 재적합",
                            "시드 10 · ¼ · 확인 · 원본","시드 10 · ¼ · 확인 · 재적합"])
    fig.text(.025,.925,"DO 센서에 대응시키는 폭기 구역을 바꾸었을 때의 제어 효과",fontsize=15,weight="bold")
    fig.text(.025,.84,"각 점은 같은 공정에서 원 정책과 중간 출력층을 운전한 차이입니다. 기간별 12일, 날짜별 공정 구성원 5개를 짝지었습니다.",fontsize=10)
    handles = [Line2D([],[],marker=m,color=c,linestyle="",label=s) for m,c,s in
               (("o",colors[0],"기존 구역 1·2·3"),("D",colors[1],"센서 위치 구역 3·4·5"))]
    fig.legend(handles=handles,loc="lower right",bbox_to_anchor=(.98,.03),frameon=False,ncol=2,
               handletextpad=.25,columnspacing=1)
    fig.text(.025,.09,"음영은 지표별 과거 채택 범위입니다. 공기는 절감률 > 0%, 초과 시간은 변화 ≤ 0분/일,",fontsize=9)
    fig.text(.025,.045,"평균 NH₄는 변화 ≤ +0.05 mg/L를 요구합니다. 두 공정이 모든 조건을 함께 충족해야 합니다.",fontsize=9)
    fig.savefig(path,dpi=160,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("metrics",type=Path)
    p.add_argument("image",type=Path)
    args = p.parse_args()
    plot(pd.read_csv(args.metrics),args.image)
