"""Render the eligible schedule results and paired continuation contrasts."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

directory=Path(sys.argv[1])
table=pd.read_csv(directory/'summary.csv')
history=pd.read_csv(directory/'history_summary.csv')
fig, axes=plt.subplots(1,2,figsize=(9,3.2))
for offset,(world,label,color) in enumerate([('raw','Original','#17557a'),('refit','Refit','#9d512d')]):
    x=table.query("world==@world and subset=='all'").set_index('arm').loc[['neutral','free','fixed','terminal']]
    y=np.arange(4)+(offset-.5)*.20
    axes[0].errorbar(x.saving,y,xerr=[x.saving-x.lo,x.hi-x.saving],fmt='o',color=color,capsize=3,label=label)
    h=history[history.world==world].set_index('arm').loc[['e223','e224']]
    axes[1].errorbar(h.next_nh,np.arange(2)+(offset-.5)*.20,
                     xerr=[h.next_nh-h.lo,h.hi-h.next_nh],fmt='o',color=color,capsize=3)
axes[0].set_yticks(range(4),['Feedback','Free','Final block 1.0','Final NH4 cap'])
axes[0].axvline(5,ls=':',color='.4')
axes[0].set_xlabel('Air saved vs. recorded replay (%)')
axes[1].set_yticks(range(2),['e223','e224'])
axes[1].set_xlabel('Next 6 h NH4 difference (mg N/L)')
axes[1].axvline(.05,ls=':',color='.4')
for ax in axes:
    ax.invert_yaxis()
    ax.axvline(0,color='.7',lw=.8)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
fig.tight_layout(rect=[0,.12,1,1])
fig.savefig(directory/'terminal.png',dpi=160)
