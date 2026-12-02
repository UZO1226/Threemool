"""Check both external fits by directly scoring candidate pairs, including the penalty."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pair_fit import PROJECT, VALUE, WIDTHS, WORLDS, HistoricalStudy, library, training_data
from profile_results import save_complete


def loss(x, y, weights, reference):
    n,slots,actions,_ = x.shape
    err = np.einsum("nsad,sd->nsa",x,weights) - y
    residuals = np.column_stack((np.zeros(n),err.reshape(n,slots*actions)))
    squared = (residuals-residuals[np.arange(n),reference,None])**2
    mse = squared.sum()/(n*slots*actions)
    scale = np.sqrt((x*x).mean(axis=(0,2)))
    scale[scale==0] = 1.
    return mse + .01/slots*np.square(weights*scale).sum()


def verify(root, seed):
    study=HistoricalStudy(seed,root/VALUE)
    days=library(root,study)[0]["day"]
    xs,ys,best=training_data(root,study,days)
    rows=[]
    folder=root/PROJECT/f"s{seed}"
    with np.load(folder/"models"/"external.npz") as model:
        np.testing.assert_array_equal(model["days"],days)
        np.testing.assert_array_equal(model["best"],best)
        for rep,width in WIDTHS.items():
            for w,world in enumerate(WORLDS):
                x=xs[w,...,:width]
                for name,anchor in (("best",best),("neutral",np.zeros(len(best),dtype=int))):
                    other="neutral" if name=="best" else "best"
                    own=loss(x,ys[w],model[f"{name}_{rep}"][w],anchor)
                    comparison=loss(x,ys[w],model[f"{other}_{rep}"][w],anchor)
                    assert own <= comparison + 1e-6
                    rows.append(dict(seed=seed,world=world,representation=rep,reference=name,days=len(days),
                                     nonneutral_best=int(np.count_nonzero(best)),own_objective=own,
                                     alternate_objective=comparison))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    a=p.parse_args()
    table=verify(a.root,a.seed)
    save_complete(table,a.root/PROJECT/f"s{a.seed}"/"training_objective.csv")
    print(table.to_string(index=False),flush=True)
