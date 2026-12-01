"""Show jointly feasible dates and unconditional mean air savings."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("summary",type=Path)
p.add_argument("output",type=Path)
a=p.parse_args()
df=pd.read_csv(a.summary).set_index(["world","arm"])
arms=["common","perfect","lag","fixed90","fixed100"]
labels=["Shared hindsight","Replan, perfect inputs","Replan, lagged inputs","Fixed 90%, lagged","Fixed 100%, lagged"]
fig,axes=plt.subplots(1,2,figsize=(9,3.7),sharey=True,layout="constrained")
for w,label,off,color in (("raw","Original",-.16,"#176181"),("refit","Refit",.16,"#b35317")):
    f=df.loc[w].loc[arms]
    y=np.arange(len(arms))+off
    axes[0].barh(y,f.days,height=.27,color=color,label=label)
    if (f.loc["common","days"]<34):
        f=f.copy()
        f.loc["common",["saving","lo","hi"]]=np.nan
    axes[1].errorbar(f.saving,y,xerr=np.stack([f.saving-f.lo,f.hi-f.saving]),fmt="o",color=color,capsize=3)
axes[0].set_yticks(np.arange(len(arms)),labels)
axes[0].invert_yaxis()
axes[0].set_xlim(0,35)
axes[0].axvline(28,color=".5",ls="--",lw=1)
axes[0].set_xlabel("Days meeting all water constraints (of 34)")
axes[0].legend(loc="lower right",frameon=False)
axes[1].axvline(5,color=".5",ls="--",lw=1)
axes[1].set_xlabel("Mean air savings and 95% block interval (%)")
fig.savefig(a.output,dpi=180)
