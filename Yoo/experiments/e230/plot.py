"""Render paired costs and daily savings during training."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

root=Path("/home/jio/fcsrl_src/results/e230")
fig,axes=plt.subplots(2,1,figsize=(7,5),sharex=True,layout="constrained")
for arm,color in [("wide","#265d89"),("narrow","#b04c30")]:
    logs=[json.loads((root/arm/"ppo"/f"seed{s}"/"training.json").read_text()) for s in range(4)]
    for ax,key in zip(axes,["cost","sampled_saving_m3"]):
        values=np.array([[row[key] for row in log] for log in logs])
        x=np.arange(1,values.shape[1]+1)
        ax.fill_between(x,values.min(0),values.max(0),color=color,alpha=.1)
        ax.plot(x,values.mean(0),color=color,label=arm,linewidth=1.3)
axes[0].axhline(.10,color="black",linestyle=":",linewidth=1)
axes[0].legend()
axes[0].set_ylabel("Daily violation fraction")
axes[1].set_ylabel("Daily air saved (m³)")
axes[1].set_xlabel("PPO update")
fig.savefig(Path(__file__).with_name("training.png"),dpi=160)
