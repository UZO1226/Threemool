"""Verify comparison with zero, ranking, and initialization using frozen artifacts."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from probe import blocks, ROOT, HERE, T, torch

with np.load(ROOT/"e1180/forecasts.npz") as z:
    samples, pred = z["seed_predictions"], z["pred"]
    rows = []
    for period, sl in [("early", slice(0,27)), ("late", slice(27,54))]:
        w = blocks.weights(z["days"][81:][sl])
        for k, name in enumerate(("NH4","DO")):
            y = z["targets"][81:][sl,:,k]
            mask = z["safe"][81:][sl,:,k]
            losses = ((samples[:,:,0,sl,:,k] - y)**2).mean(axis=(-1,-2))
            wins = int((losses[1] < losses[0]).sum())
            for i, arm in enumerate(z["arms"]):
                minutes = pred[i,0,sl,:,k]
                excess = w @ (y**2 - (minutes-y)**2).mean(1)
                auc = roc_auc_score(y.ravel()>0, minutes.ravel())
                onset_auc = roc_auc_score(y[mask]>0, pred[i,1,sl,:,k][mask])
                rows.append([period,name,arm,np.sqrt((y**2).mean()),wins,*np.r_[excess[0],np.percentile(excess[1:],[2.5,97.5])],auc,onset_auc])
    tab = pd.DataFrame(rows,columns=["period","outcome","arm","zero_rmse","F_wins","zero_minus_arm","lo","hi","duration_auc","onset_auc"])
    tab.to_csv(HERE/"review_controls.csv",index=False)
    print(tab.round(3).to_string(index=False))
equal = {"head":0, "feasibility":0}
for seed in range(32):
    initial = T.new("full",seed).encoder.state_dict()
    for arm in equal:
        stored = torch.load(ROOT/f"e1111/seed{seed}/{arm}_2880.pt", weights_only=True, map_location="cpu")["encoder"]
        assert initial.keys() == stored.keys()
        equal[arm] += int(all(torch.equal(initial[k], stored[k]) for k in stored))
print("Encoders identical to initialization out of 32:", equal)
