"""Show how many actor seeds had a jointly useful aeration schedule on each scored date."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(folder, stages, target):
    plt.rcParams.update({"font.family":["Noto Sans CJK JP","DejaVu Sans"],"axes.unicode_minus":False})
    fig,axes = plt.subplots(len(stages),1,figsize=(8.15,1.35+2.25*len(stages)),squeeze=False)
    fig.subplots_adjust(top=1-.83/fig.get_figheight(),bottom=.55/fig.get_figheight(),left=.075,right=.975,hspace=.56)
    fig.text(.075,1-.11/fig.get_figheight(),"같은 날 두 공정에서 절감 기회가 있었던 시드 수",
             fontsize=14,weight="bold",va="top")
    series = [("all_schedules","전체 22개 일정","#166778","o"),
              ("three_proposals","세 방식이 제안한 일정","#B24F24","s")]
    for ax,stage in zip(axes[:,0],stages):
        frame=pd.read_csv(folder/f"proposal_calendar_{stage}.csv",parse_dates=["day"]).sort_values("day")
        assert len(frame)==20 and (frame.stage==stage).all() and (frame.seed_count==5).all()
        start = "2021-09-11" if stage=="early" else "2021-10-21"
        assert list(frame.day)==list(pd.date_range(start,periods=20))
        assert (frame.three_proposals<=frame.all_schedules).all()
        idx=np.arange(len(frame))
        ax.vlines(idx,frame.three_proposals,frame.all_schedules,color="#AAB7BB",lw=1.7,zorder=2)
        for column,label,color,marker in series:
            ax.scatter(idx,frame[column],s=41,color=color,marker=marker,label=label,zorder=3)
        ax.set(xlim=(-.5,19.5),ylim=(-.30,5.35),yticks=range(6),ylabel="시드 수")
        ticks=[0,3,6,9,12,15,19]
        ax.set_xticks(ticks,frame.day.iloc[ticks].dt.strftime("%m/%d"))
        ax.grid(axis="y",lw=.65,color="#E1E6E8")
        ax.tick_params(length=0,pad=4)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#B5BDBF")
    axes[0,0].legend(loc="lower left",bbox_to_anchor=(0,1.01),ncol=2,frameon=False,
                      borderaxespad=0,handletextpad=.35,columnspacing=1.35)
    fig.text(.075,.09/fig.get_figheight(),"기준 운전 대비 두 공정 모두에서 수질 조건 세 가지를 지키고 공급 공기를 줄인 일정의 유무를 셌다.",
             fontsize=9,va="bottom")
    fig.savefig(target,dpi=165,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("stages",choices=("early","late"),nargs="+")
    a=p.parse_args()
    plot(a.folder,a.stages,a.output)
