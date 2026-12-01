"""Paired AUC differences under the primary frozen linear readout."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

p=argparse.ArgumentParser(description=__doc__);p.add_argument("table",type=Path);p.add_argument("output",type=Path)
args=p.parse_args()
data=pd.read_csv(args.table).query('stream=="base" and head=="linear"')
fig,axes=plt.subplots(1,2,figsize=(8,3.5),sharey=True,layout="constrained")
for ax,(w,title) in zip(axes,[("raw","Original surrogate"),("refit","Refitted surrogate")]):
    for tag,name,color,off in (("all","All five members","#286589",-.09),("without","Generating member excluded","#bb5929",.09)):
        t=data.query('world==@w and label==@tag').sort_values("seed")
        y=t.learned-np.maximum(t.raw,t.frozen)
        ax.scatter(t.seed+off,y,color=color,label=name,s=23)
    ax.axhline(.02,ls="--",lw=1,color=".45")
    ax.axhline(0,lw=.6,color=".6")
    ax.set(title=title,xlabel="Policy seed",xticks=range(8))
axes[0].set_ylabel("AUC gain over stronger comparator")
axes[1].legend(fontsize=8,frameon=False)
fig.savefig(args.output,dpi=180)
