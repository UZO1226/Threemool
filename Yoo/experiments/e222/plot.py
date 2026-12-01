"""Plot 34-day candidate means and scaled schedule controls in each surrogate."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def draw(root, path):
    t = pd.read_csv(root/"e222/results.csv").query("days==34").groupby(["model","arm"]).mean(numeric_only=True)
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,layout="constrained")
    for j,w in enumerate(("raw","refit")):
        frame=t.loc[w]
        for i,(key,label) in enumerate((("mean","Mean NH4 (mg N/L)"),("nh","NH4 > 4 (min per 23.75 h)"))):
            ax=axes[i,j]
            ax.scatter(frame.saved,frame[key],s=18,c="#9099a5",alpha=.65,label="Candidate settings")
            for arms,color,mark,name in [(["record","record95","record90","record85"],"#a34b00","s","Recorded schedule"),
                                         (["dwell_actor12"],"#006b66","D","FCSRL + shield + dwell limit"),
                                         (["matched"],"#6c3c89","X","Budget-matched schedule")]:
                g=frame.loc[arms].sort_values("saved")
                ax.plot(g.saved,g[key],color=color,marker=mark,ms=6,linewidth=1.4,label=name)
            ax.axhline(frame.loc["record",key],color="#555555",lw=.7,ls="--")
            ax.grid(alpha=.2)
            if i==0:ax.set_title("Original model" if w=="raw" else "Refitted model")
            if j==0:ax.set_ylabel(label)
            if i==1:ax.set_xlabel("Air saved vs. recorded operation (%)")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(path,dpi=150)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("path",type=Path)
    a=p.parse_args()
    draw(a.root,a.path)
