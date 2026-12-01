"""Display the probability of failing the daily water criteria by perturbation size."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

folder=Path(__file__).resolve().parent
d=pd.read_csv(folder/"sensitivity.csv")
d=d[~d.perturbation.isin(["minus","plus"])].copy()
d["sd"]=d.perturbation.astype(float)
fig,axes=plt.subplots(1,2,figsize=(8,3.8),sharey=True,layout="constrained")
for ax,(w,g) in zip(axes,d.groupby("world",sort=True)):
    for (split,mode),sub in g.groupby(["split","control"]):
        sub=sub.sort_values("sd")
        color="#256491" if mode=="feedback" else "#ac6335"
        ax.plot(sub.sd,100*sub.failure,color=color,ls="-" if split=="train" else "--",marker="o",label=f"{mode}, {split}")
    ax.set_xscale("log")
    ax.axhline(30,color=".5",ls=":",lw=1)
    ax.set_xlabel("SD of airflow multiplier")
    ax.set_title("Original surrogate" if w=="raw" else "Refitted surrogate")
axes[0].set_ylabel("Days × members failing (%)")
axes[1].legend(fontsize=8)
fig.savefig(folder/"sensitivity.png",dpi=160)
