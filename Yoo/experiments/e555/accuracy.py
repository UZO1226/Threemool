"""Evaluate signed 30-hour air contrasts on the physically changed e554 pairs."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def sign(x):
    return np.sign(np.where(np.abs(x)>1e-8,x,0.))


def report(root):
    all_predictions = pd.read_csv(HERE/"predictions.csv")
    keys = ["seed","stage","world","day","member"]
    observed = pd.concat([pd.read_csv(root/"e554_paired_sixty_effect"/f"s{s}"/"pairs.csv") for s in range(10,15)])
    changed = observed[(observed["last"]==0)&(sign(observed.air15)!=0)].set_index(keys)
    pred = all_predictions.set_index(keys)
    assert changed.index.is_unique and pred.index.is_unique and changed.index.isin(pred.index).all()
    paired = pred.loc[changed.index].reset_index()
    np.testing.assert_allclose(paired.actual,changed.air120,atol=1e-8,rtol=0)
    rows = []
    for (seed,stage,world),g in paired.groupby(["seed","stage","world"]):
        y = sign(g.actual)
        raw,refit = sign(g.pred_raw),sign(g.pred_refit)
        for model,guess in (("raw",raw),("refit",refit),("agreement",np.where(raw==refit,raw,0))):
            test = (y!=0)&(guess!=0)
            rows.append(dict(seed=seed,stage=stage,world=world,predictor=model,changed=len(g),
                    truth_tied=int((y==0).sum()),covered=int(test.sum()),correct=int((y[test]==guess[test]).sum()),
                    higher_costs_more_correct=int((y[test]==1).sum()),
                    actual_reversal=int((test&(y==-1)).sum()),correct_reversal=int((test&(y==-1)&(guess==-1)).sum())))
    pd.DataFrame(rows).to_csv(HERE/"accuracy.csv",index=False)


if __name__=="__main__":
    report(Path(sys.argv[1]))
