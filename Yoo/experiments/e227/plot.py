"""Plot savings against the same recorded-command reference in both worlds."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

folder = Path(sys.argv[1])
frame = pd.read_csv(folder/"summary.csv").query("reference == 'record'")
arms = ["neutral", "single", "greedy", "upper", "pair"]
fig, ax = plt.subplots(figsize=(7.2, 3.5))
for j, (world, color) in enumerate([("raw","#2e6482"), ("refit","#a35532")]):
    part = frame[frame.world==world].set_index("arm").loc[arms]
    y = np.arange(len(arms)) + (j-.5)*.26
    ax.errorbar(part.saving, y, xerr=[part.saving-part.lo,part.hi-part.saving],
                fmt="o", color=color, capsize=3, label=world)
ax.set_yticks(np.arange(len(arms)), ["Feedback", "Single cut", "Deepest allowed cut",
                                    "All admissible paths", "e225 paired plan"])
ax.invert_yaxis()
ax.axvline(0, color="0.6", lw=1)
ax.axvline(5, color="0.3", ls=":", label="5% target")
ax.set_xlabel("Mean air saved vs. recorded-command replay (%)")
ax.legend(frameon=False, ncol=3, loc="lower right")
fig.tight_layout()
fig.savefig(folder/"savings.png",dpi=160)
