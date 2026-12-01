"""Show matched development outcomes and air savings for all three experiments."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


ROWS = (
    ("e284_prospective","cumulative","기존 누적 제어"),
    ("e284_prospective","paired","두 명령 비교"),
    ("e284_prospective","unconditional","초과 예측 시 보류"),
    ("e285_reference_input","both","NH₄와 DO 기준 교체"),
    ("e285_reference_input","ammonia","NH₄ 기준만 교체"),
    ("e286_paired_profiles","soft_actor","Actor 특징과 절감 가중치"),
    ("e286_paired_profiles","hard_actor","Actor 특징과 최선 후보"),
    ("e286_paired_profiles","soft_raw","원 관측과 절감 가중치"),
    ("e286_paired_profiles","constant","상수 출력층"),
)


def plot(root, output, rows=ROWS):
    data = {project: pd.read_csv(root/project/"metrics.csv").set_index(["method","stage","world","seed"])
            for project in dict.fromkeys(row[0] for row in rows)}
    plt.rcParams.update({"font.family":["Noto Sans CJK JP","DejaVu Sans"],"font.size":10,"axes.unicode_minus":False})
    colors = ["#e9e9e7","#eed3a0","#c5deef","#265e55"]
    fig, axes = plt.subplots(1,2,figsize=(15,max(6.6,3+.40*len(rows))),sharey=True)
    fig.subplots_adjust(left=.165,right=.98,top=.77,bottom=.23,wspace=.045)
    for ax, stage, title in zip(axes,("early","late"),("9월 11~30일","10월 21일~11월 9일")):
        values, codes = [], []
        for project, method, _ in rows:
            records = data[project].loc[[(method,stage,w,s) for w in ("raw","refit") for s in range(10,15)]]
            saving = records.saving_pct.to_numpy()
            water = (records.nh <= 0) & (records["do"] <= 0) & (records.mean_nh4 <= .05)
            code = (saving >= .5).astype(int)+2*water.to_numpy(dtype=int)
            np.testing.assert_array_equal(code==3,records.strong)
            values.append(saving)
            codes.append(code)
        ax.imshow(codes,aspect="auto",cmap=ListedColormap(colors),vmin=-.5,vmax=3.5,interpolation="nearest")
        for i,(nums, states) in enumerate(zip(values,codes)):
            for j,(num,state) in enumerate(zip(nums,states)):
                if abs(num) < .005:
                    num = 0.
                ax.text(j,i,f"{num:.2f}",ha="center",va="center",fontsize=8.8,color="white" if state==3 else "#182b32")
        ax.set_title(title,pad=14,fontweight="bold")
        ax.set_xticks(range(10),labels=list(range(10,15))*2)
        ax.set_yticks(range(len(rows)),labels=[r[2] for r in rows])
        ax.axvline(4.5,color="white",lw=3)
        for y in [i-.5 for i in range(1,len(rows)) if rows[i][0] != rows[i-1][0]]:
            ax.axhline(y,color="white",lw=3)
        for y in np.arange(.5,len(rows)-1):
            ax.axhline(y,color="white",lw=.7)
        for x in np.arange(.5,9):
            ax.axvline(x,color="white",lw=.7)
        for x,lab in ((.25,"원본 공정 시드"),(.75,"재적합 공정 시드")):
            ax.text(x,-.10,lab,transform=ax.transAxes,ha="center")
        ax.tick_params(length=0,pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("같은 날짜와 시드에서 본 공급 공기와 수질",x=.165,y=.95,ha="left",fontsize=18,fontweight="bold")
    fig.text(.165,.875,"각 칸의 숫자는 무감량 FCSRL과 Park 대비 공급 공기 절감률(%)이다. 음수는 공급 증가다.",fontsize=11)
    fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,("둘 다 미달","공기만 달성","세 수질만 달성","공기와 세 수질 달성"))],
               loc="lower center",bbox_to_anchor=(.55,.048),ncol=4,frameon=False)
    fig.text(.165,.033,"공기 기준은 0.5% 이상 절감. 수질 기준은 NH₄와 최대 DO 초과 시간 비증가, 평균 NH₄ 증가 0.05 mg/L 이내.",fontsize=9)
    fig.savefig(output,dpi=160,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    plot(a.root,a.output)
