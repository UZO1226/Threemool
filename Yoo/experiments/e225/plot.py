"""Air savings with date-block intervals and number of water-compliant members."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("summary",type=Path)
p.add_argument("output",type=Path)
a=p.parse_args()
df=pd.read_csv(a.summary).query('reference=="record"').set_index(["world","arm"])
arms=["fixed100","fixed95","fixed90","front","pair"]
fig,axes=plt.subplots(1,2,figsize=(9,3.7),sharey=True,layout="constrained")
for w,label,off,color in (("raw","Original",-.15,"#176181"),("refit","Refit",.15,"#b35317")):
    f=df.loc[w].loc[arms]
    y=np.arange(len(arms))+off
    axes[0].errorbar(f.saving,y,xerr=np.stack([f.saving-f.lo,f.hi-f.saving]),fmt="o",color=color,capsize=3,label=label)
    axes[1].barh(y,f.period_members,height=.25,color=color)
axes[0].set_yticks(np.arange(5),["Fixed 100%","Fixed 95%","Fixed 90%","First half only","Both halves"])
axes[0].invert_yaxis()
axes[0].axvline(5,ls="--",lw=1,color=".5")
axes[0].set_xlabel("Mean air savings vs record replay (%)")
axes[0].legend(frameon=False)
axes[1].set_xlim(0,5.2)
axes[1].set_xlabel("Members meeting all period water limits (of 5)")
fig.savefig(a.output,dpi=180)
